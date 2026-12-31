import os, time, argparse, pickle, json
import numpy as np
import torch
import torch.optim as optim

from HASM_Rec_model import HASMRec

device = torch.device("cpu")

class HASMConfig:
    DATASET = {
        "DOD": dict(d_h=128, tau=0.2, lam_s=0.7, lam_d=0.3, alpha=0.3, beta=0.6, budget=2.0, mode="road"),
        "TKY": dict(d_h=192, tau=0.4, lam_s=0.6, lam_d=0.4, alpha=0.1, beta=0.5, budget=1.0, mode="transit"),
    }
    L = 2
    tau_s, tau_b, tau_a = 0.75, 0.60, 0.65
    delta = 0.5
    dropout = 0.2
    K = 10
    n_neg = 5
    patience = 10
    TopK = 10
    win = 5
    n_proto = 8
    M_f = 3
    T = 20
    bs = 256
    lr, weight_decay = 1e-3, 1e-5

    def __init__(self, dataset="NBO"):
        self.__dict__.update(self.DATASET[dataset])
        self.dataset = dataset


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="NBO", type=str,
                    choices=["DOD", "DOD", "CPT", "TKY"], help="dataset.")
parser.add_argument("--setting", default="WS", type=str,
                    choices=["WS", "UC", "PC", "UCPC"], help="entity-availability setting.")
parser.add_argument("--AF", default="w/AF", type=str,
                    choices=["w/AF", "w/o AF"], help="accessibility filtering condition.")
parser.add_argument("--seed", default=0, type=int, help="first random seed of the 5 independent runs.")
parser.add_argument("--seeds", default=5, type=int, help="number of independent random seeds.")
parser.add_argument("--lr", default=1e-3, type=float, help="learning rate.")
parser.add_argument("--weight_decay", default=1e-5, type=float, help="Adam weight decay.")
parser.add_argument("--batch_size", default=256, type=int, help="batch size.")
parser.add_argument("--epochs", default=200, type=int, help="maximum epochs; early stopping patience 10 on validation N@10.")
parser.add_argument("--clip_norm", default=5.0, type=float, help="clip norm for preventing gradient exploding.")
parser.add_argument("--data_root", default="../dataset/", type=str, help="root of the  datasets.")
FLAGS = parser.parse_args()

cfg = HASMConfig(FLAGS.dataset)
cfg.bs, cfg.lr, cfg.weight_decay = FLAGS.batch_size, FLAGS.lr, FLAGS.weight_decay
print("\nParameters:", json.dumps({k: v for k, v in cfg.__dict__.items() if not k.startswith("DATASET")}, default=str, indent=1))

def get_data_list(ftrain, batch_size):
    train_list = []
    with open(ftrain, 'r') as f:
        for eachline in f:
            eachline = eachline.strip().split('\t')
            if len(eachline) < 3:
                continue
            u, p, l = int(eachline[0]), int(eachline[1]), float(eachline[2])
            train_list.append([u, p, l])
    num_batches_per_epoch = int((len(train_list) - 1) / batch_size) + 1
    return num_batches_per_epoch, train_list


def load_hasm_inputs(info, nei, cfg, setting, device=device):
    keys = ("H0_idx", "H0_val", "H0_shape", "w_e", "X_v", "m_v", "cold_mask", "N", "M")
    if all(k in info for k in keys):
        H0 = torch.sparse_coo_tensor(
            torch.as_tensor(info["H0_idx"], dtype=torch.long),
            torch.as_tensor(info["H0_val"], dtype=torch.float),
            tuple(info["H0_shape"])).coalesce().to(device)
        return (H0,
                torch.as_tensor(info["w_e"], dtype=torch.float, device=device),
                torch.as_tensor(info["X_v"], dtype=torch.float, device=device),
                torch.as_tensor(info["m_v"], dtype=torch.float, device=device),
                torch.as_tensor(info["cold_mask"], dtype=torch.bool, device=device),
                int(info["N"]), int(info["M"]), False)

    N, M = int(info["user_num"]), int(info["poi_num"])

    ufeat = info["user_feature_dict"]
    pfeat = info["poi_feature_dict"]
    extra = [nei[k] for k in ("poi_landmark_dict", "poi_facility_dict",
                              "poi_rating_dict", "poi_location_dict") if k in nei]
    def rows(d, pid=None):
        return [np.asarray(d[i], dtype=np.float32) if pid is None else
                np.concatenate([np.asarray(d[i], dtype=np.float32)] +
                               [np.asarray(e[i], dtype=np.float32) for e in extra])
                for i in sorted(d)]
    def project(rws, d_h, seed=0):
        n = max(len(r) for r in rws)
        R = np.random.default_rng(seed).normal(0, 1 / np.sqrt(n), (n, d_h)).astype(np.float32)
        out = np.zeros((len(rws), d_h), np.float32)
        for i, r in enumerate(rws):
            out[i] = (r[:n, None] * R[:len(r)]).sum(0)
        return out
    X_v = np.vstack([project(rows(ufeat), cfg.d_h, 0),
                     project(rows(pfeat, True), cfg.d_h, 1)])

    cold_mask = np.zeros(N + M, dtype=bool)
    if setting in ("PC", "UCPC"): cold_mask[N:] = True
    if setting in ("UC", "UCPC"): cold_mask[:N] = True

    # H0: legacy one-hop neighbour groups as a PLACEHOLDER incidence structure.
    # [FILL] replace with the frozen tri-view H0 = [Hs|Hb|Ha] of Section 4.1.1.
    edges = []
    for u, (ns, _) in nei.get("user_nei_dict", {}).items():
        if len(ns): edges.append([int(u)] + [int(x) for x in ns])
    for p, (ns, _) in nei.get("poi_nei_dict", {}).items():
        if len(ns): edges.append([N + int(p)] + [N + int(x) for x in ns])
    ri, ci = [], []
    for e, nodes in enumerate(edges):
        for v in set(nodes):
            if 0 <= v < N + M:
                ri.append(v); ci.append(e)
    H0 = torch.sparse_coo_tensor(torch.tensor([ri, ci], dtype=torch.long),
                                 torch.ones(len(ri)), (N + M, max(len(edges), 1))).coalesce().to(device)
    w_e = torch.ones(max(len(edges), 1), device=device)
    m_v = np.ones((N + M, cfg.M_f), np.float32)      # [FILL] real modality-observation mask
    return (H0, w_e, torch.as_tensor(X_v, device=device),
            torch.as_tensor(m_v, device=device),
            torch.as_tensor(cold_mask, dtype=torch.bool, device=device), N, M, True)

def get_batch_instances(data_list, data, cfg, AF="w/AF", shuffle=True, train=True, seed=0):
    rng = np.random.default_rng(seed)
    recs = list(data_list)
    if shuffle: rng.shuffle(recs)
    P_all, M, T = data["P_all"], data["M"], cfg.T
    trajs = data["trajs"]
    for s in range(0, len(recs), cfg.bs):
        chunk = recs[s:s + cfg.bs]
        B = len(chunk)
        users = np.array([r[0] for r in chunk], dtype=np.int64)
        pos = np.array([r[1] for r in chunk], dtype=np.int64)
        taus = np.array([r[2] for r in chunk], dtype=np.float32)
        if train:
            neg = rng.choice(P_all, size=(B, cfg.n_neg), replace=True)
            cand = np.concatenate([pos[:, None], neg], 1)
        else:
            cand = np.tile(P_all, (B, 1))
            for i, p in enumerate(pos):
                j = int(np.where(P_all == p)[0][0])
                cand[i, [0, j]] = cand[i, [j, 0]]
        C = cand.shape[1]


        sp = np.zeros((B, T), np.int64); sm = np.zeros((B, T), np.float32)
        for i, u in enumerate(users):
            hist = trajs.get(int(u), [])[-T:]
            if hist:
                sp[i, :len(hist)] = hist; sm[i, :len(hist)] = 1.0


        A_u_p_t = np.zeros((B, C, 3), np.float32)
        A_p_seq = np.zeros((B, T, 3), np.float32)
        A_seq_mask = np.ones((B, T, 3), np.float32)
        A_u_p_t_t = np.zeros((B, T, 3), np.float32)
        I_ac = (A_u_p_t >= cfg.delta).all(-1).astype(np.float32)

        yield dict(
            user=torch.as_tensor(users, dtype=torch.long),
            poi_cand=torch.as_tensor(cand, dtype=torch.long),
            A_u_p_t=torch.as_tensor(A_u_p_t), I_ac=torch.as_tensor(I_ac),
            y_ac=torch.as_tensor(I_ac.copy()), pos_idx=0,
            seq_poi=torch.as_tensor(sp, dtype=torch.long),
            A_p_seq=torch.as_tensor(A_p_seq), A_seq_mask=torch.as_tensor(A_seq_mask),
            A_u_p_t_t=torch.as_tensor(A_u_p_t_t),
            seq_mask=torch.as_tensor(sm),
        )



def metrics(model, batches, H0, w_e, X_v, m_v, cold_mask, cfg, Ns=(5, 10), timing=False):
    model.eval()
    R = {N: 0.0 for N in Ns}; ND = {N: 0.0 for N in Ns}
    AW = {N: 0.0 for N in Ns}; IH = {N: 0.0 for N in Ns}
    nD = excl = insuff = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for b in batches:
            pred, q, _, _ = model(b, H0, w_e, X_v, m_v, cold_mask, train=False)
            B, C = pred.shape
            tk = torch.topk(pred, max(Ns), dim=-1).indices
            ar = torch.arange(B)
            gt_valid = b["I_ac"][ar, b["pos_idx"]]
            excl += (gt_valid == 0).sum().item()
            insuff += (b["I_ac"].sum(-1) < cfg.K).sum().item()
            for N in Ns:
                t = tk[:, :N]
                hit = (t == b["pos_idx"]).any(-1).float() * gt_valid
                R[N] += hit.sum().item()
                ranks = (t == b["pos_idx"]).float()
                dcg = (ranks / torch.log2(torch.arange(2, N + 2, dtype=torch.float))).sum(-1)
                ND[N] += (dcg * gt_valid).sum().item()
                q_top = torch.gather(q, 1, t)
                pad = torch.gather(b["I_ac"], 1, t).float()                # zero-padding, fixed K
                AW[N] += (q_top * pad).sum().item()
                IH[N] += ((q_top < cfg.delta).float() * pad).sum().item()
            nD += B
    wall = time.perf_counter() - t0
    out = {}
    for N in Ns:
        out[f"R@{N}"] = R[N] / nD
        out[f"N@{N}"] = ND[N] / nD
        out[f"AWR@{N}"] = AW[N] / (nD * N)
        out[f"IHR@{N}"] = IH[N] / (nD * N)
    out.update(rho=excl / nD, insuff=insuff / nD, Q=nD, C=C, wall=wall)
    return out


def run_seed(seed):
    prefix = {"WS": "Warm_UP", "UC": "Ucold", "PC": "Pcold", "UCPC": "UCPC"}[FLAGS.setting]
    nei_file = {"WS": "Warm_UP.pkl", "UC": "neighbor_Ucold.pkl",
                "PC": "neighbor_Pcold.pkl", "UCPC": "neighbor_UCPC.pkl"}[FLAGS.setting]
    root = os.path.join(FLAGS.data_root, FLAGS.dataset)
    f_info  = os.path.join(root, "UP_information.pkl")
    f_neighbor = os.path.join(root, nei_file)
    f_train = os.path.join(root, f"{prefix}_training.dat")
    f_test  = os.path.join(root, f"{prefix}_validation.dat")
    f_model = os.path.join(root, f"HASMRec_{prefix}_")
    mode = prefix

    with open(f_info, "rb") as f:
        info = pickle.load(f)
    with open(f_neighbor, "rb") as f:
        nei = pickle.load(f)

    H0, w_e, X_v, m_v, cold_mask, N, M, placeholder = load_hasm_inputs(
        info, nei, cfg, FLAGS.setting)
    if placeholder:
        print("[adapter] WARNING: accessibility tables are zero+mask placeholders. "
              "Reported numbers are a smoke test, NOT paper results.")

    train_steps, train_list = get_data_list(f_train, cfg.bs)
    test_steps, test_list = get_data_list(f_test, cfg.bs)
    print(f"mode: {mode} | train batches: {train_steps} | test queries: {len(test_list)}")

    # trajectories from the TRAINING split only; never from validation/test
    trajs = {}
    for u, p, _ in sorted(train_list, key=lambda r: r[2]):
        trajs.setdefault(int(u), []).append(int(p))
    data = dict(P_all=np.arange(M, dtype=np.int64), M=M, trajs=trajs)

    model = HASMRec(cfg, N, M).to(device)
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                     lr=cfg.lr, weight_decay=cfg.weight_decay)

    best, wait, best_state = -1.0, 0, None
    for epoch in range(FLAGS.epochs):
        model.train()
        start_time = time.time()
        tot, nb = 0.0, 0
        for b in get_batch_instances(train_list, data, cfg, FLAGS.AF, True, True, seed + epoch):
            opt.zero_grad()
            _, _, losses, _ = model(b, H0, w_e, X_v, m_v, cold_mask, train=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), FLAGS.clip_norm)
            opt.step(); tot += losses["total"].item(); nb += 1
        val = metrics(model, get_batch_instances(test_list, data, cfg, FLAGS.AF, False, False),
                      H0, w_e, X_v, m_v, cold_mask, cfg)
        if val["N@10"] > best:
            best, wait = val["N@10"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience: break
        print(f"[{FLAGS.dataset}/{FLAGS.setting}/{FLAGS.AF} seed{seed}] "
              f"Epoch {epoch+1}/{FLAGS.epochs}, Loss: {tot/max(nb,1):.3f}, "
              f"valN@10 {val['N@10']:.4f}, Time: {time.time()-start_time:.1f}s")

    model.load_state_dict(best_state)
    torch.save(best_state, f"{f_model}seed{seed}.pt")
    res = metrics(model, get_batch_instances(test_list, data, cfg, FLAGS.AF, False, False),
                  H0, w_e, X_v, m_v, cold_mask, cfg, timing=True)
    res.update(Q_test=len(test_list))
    return res


if __name__ == '__main__':
    out = [run_seed(s) for s in range(FLAGS.seed, FLAGS.seed + FLAGS.seeds)]
    keys = ["R@5", "R@10", "N@5", "N@10", "AWR@5", "AWR@10", "IHR@5", "IHR@10", "rho", "insuff", "Q", "C", "wall"]
    for k in keys:
        v = np.array([r[k] for r in out])
        print(f"{k}: {v.mean():.4f} ± {v.std():.4f}" if k not in ("Q", "C") else f"{k}: {v.mean():.0f}")
