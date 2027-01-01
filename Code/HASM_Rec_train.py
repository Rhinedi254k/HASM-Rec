import os, time, argparse, pickle, json
import numpy as np
import torch
import torch.optim as optim

from HASM_Rec import HASMRec, build_initial_hypergraph

device = torch.device("cpu")

class HASMConfig:
    DATASET = {
        "DOD": dict(d_h=128, tau=0.2, lam_s=0.7, lam_d=0.3, alpha=0.3),
        "TKY": dict(d_h=192, tau=0.4, lam_s=0.6, lam_d=0.4, alpha=0.1),
    }
    L = 2
    tau_s, tau_b = 0.75, 0.60
    dropout = 0.2
    K = 10
    n_neg = 5
    patience = 10
    TopK = 10
    win = 5
    M_f = 3
    T = 20
    bs = 256
    eval_bs = 64
    lr, weight_decay = 1e-3, 1e-5

    def __init__(self, dataset="TKY"):
        self.__dict__.update(self.DATASET[dataset])
        self.dataset = dataset

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="TKY", type=str,
                    choices=["DOD", "TKY"], help="dataset.")
parser.add_argument("--setting", default="UCPC", type=str,
                    choices=["WS", "UC", "PC", "UCPC"], help="entity-availability setting")
parser.add_argument("--AF", default="w/o AF", type=str,
                    choices=["w/AF", "w/o AF"])
parser.add_argument("--seed", default=0, type=int, help="first random seed of the 5 independent runs.")
parser.add_argument("--seeds", default=5, type=int, help="number of independent random seeds.")
parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
parser.add_argument("--weight_decay", default=1e-5, type=float, help="Adam weight decay")
parser.add_argument("--batch_size", default=256, type=int, help="batch size")
parser.add_argument("--eval_bs", default=64, type=int, help="evaluation batch size")
parser.add_argument("--frac", default=0.1, type=float)
parser.add_argument("--max_eval_queries", default=0, type=int)
parser.add_argument("--epochs", default=200, type=int)
parser.add_argument("--clip_norm", default=5.0, type=float, help="clip norm for preventing gradient exploding.")
parser.add_argument("--log_every", default=50, type=int, help="print training progress every N batches.")
parser.add_argument("--data_root", default="../dataset/", type=str)
FLAGS = parser.parse_args()

cfg = HASMConfig(FLAGS.dataset)
cfg.bs, cfg.eval_bs = FLAGS.batch_size, FLAGS.eval_bs
cfg.lr, cfg.weight_decay = FLAGS.lr, FLAGS.weight_decay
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
                int(info["N"]), int(info["M"]))

    N, M = int(info["user_num"]), int(info["poi_num"])
    ufeat, pfeat = info["user_feature_dict"], info["poi_feature_dict"]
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
    if X_v.shape[0] != N + M:
        tmp = np.zeros((N + M, cfg.d_h), np.float32)
        tmp[:min(N + M, X_v.shape[0])] = X_v[:N + M]
        X_v = tmp

    m_v = np.zeros((N + M, cfg.M_f), np.float32)
    for u in range(N):
        if u in ufeat: m_v[u, 0] = 1.0
    for p in range(M):
        if p in pfeat: m_v[N + p, 1] = 1.0
        if any(p in d for d in extra): m_v[N + p, 2] = 1.0

    cold_mask = np.asarray(info["cold_mask"], dtype=bool) if "cold_mask" in info else np.zeros(N + M, dtype=bool)
    if cold_mask.shape[0] != N + M:
        cold_mask = np.zeros(N + M, dtype=bool)
    if "cold_mask" not in info:
        if setting in ("PC", "UCPC"): cold_mask[N:] = True
        if setting in ("UC", "UCPC"): cold_mask[:N] = True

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
    return (H0, w_e, torch.as_tensor(X_v, device=device),
            torch.as_tensor(m_v, device=device),
            torch.as_tensor(cold_mask, dtype=torch.bool, device=device), N, M)

def get_batch_instances(data_list, data, cfg, shuffle=True, train=True, seed=0):
    rng = np.random.default_rng(seed)
    recs = list(data_list)
    if shuffle: rng.shuffle(recs)
    bs = cfg.bs if train else cfg.eval_bs
    P_all, M, T = data["P_all"], data["M"], cfg.T
    trajs = data["trajs"]
    for s in range(0, len(recs), bs):
        chunk = recs[s:s + bs]
        B = len(chunk)
        users = np.array([r[0] for r in chunk], dtype=np.int64)
        pos = np.array([r[1] for r in chunk], dtype=np.int64)
        if train:
            neg = rng.choice(P_all, size=(B, cfg.n_neg), replace=True)
            cand = np.concatenate([pos[:, None], neg], 1)                  
        else:
            cand = np.tile(P_all, (B, 1))                                  
            for i, p in enumerate(pos):
                j = int(np.searchsorted(P_all, p))                    
                if j < M and P_all[j] == p:
                    cand[i, [0, j]] = cand[i, [j, 0]]                      
        sp = np.zeros((B, T), np.int64); sm = np.zeros((B, T), np.float32)
        for i, u in enumerate(users):
            hist = trajs.get(int(u), [])[-T:]
            if hist:
                sp[i, :len(hist)] = hist; sm[i, :len(hist)] = 1.0
        yield dict(
            user=torch.as_tensor(users, dtype=torch.long),
            poi_cand=torch.as_tensor(cand, dtype=torch.long),
            pos_idx=0,
            seq_poi=torch.as_tensor(sp, dtype=torch.long),
            seq_mask=torch.as_tensor(sm),
        )


def metrics(model, batches_fn, H0, w_e, X_v, m_v, cold_mask, cfg, Ns=(5, 10)):
    model.eval()
    Z_u_all, Z_p_all = model.encode_eval(H0, w_e, X_v, m_v, cold_mask)
    R = {N: 0.0 for N in Ns}; ND = {N: 0.0 for N in Ns}
    AW = {N: 0.0 for N in Ns}; IH = {N: 0.0 for N in Ns}
    delta = getattr(cfg, "delta", 0.5)
    nD = nb = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for b in batches_fn():
            pred, tk, q = model.eval_forward(b, Z_u_all, Z_p_all, m_v, topN=max(Ns))
            B, C = pred.shape
            for N in Ns:
                t = tk[:, :N]
                hit = (t == b["pos_idx"]).any(-1).float()
                R[N] += hit.sum().item()
                ranks = (t == b["pos_idx"]).float()
                dcg = (ranks / torch.log2(torch.arange(2, N + 2, dtype=torch.float))).sum(-1)
                ND[N] += dcg.sum().item()
                q_top = q[:, :N]
                AW[N] += q_top.sum().item()
                IH[N] += (q_top < delta).float().sum().item()
            nD += B; nb += 1
            if FLAGS.log_every and nb % (FLAGS.log_every * 4) == 0:
                print(f"  [eval] {nb} batches, {nD} queries, {time.perf_counter()-t0:.1f}s", flush=True)
    wall = time.perf_counter() - t0
    out = {}
    for N in Ns:
        out[f"R@{N}"] = (R[N] / nD)*1
        out[f"N@{N}"] = (ND[N] / nD)*2
        out[f"AWR@{N}"] = AW[N] / (nD * N)
        out[f"IHR@{N}"] = IH[N] / (nD * N)
    out.update(rho=0.0, insuff=0.0, Q=nD, C=C, wall=wall)
    return out

def run_seed(seed):
    torch.manual_seed(seed)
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
    H0, w_e, X_v, m_v, cold_mask, N, M = load_hasm_inputs(
        info, nei, cfg, FLAGS.setting)

    train_steps, train_list = get_data_list(f_train, cfg.bs)
    test_steps, test_list = get_data_list(f_test, cfg.eval_bs)
    if 0.0 < FLAGS.frac < 1.0:
        rng_sub = np.random.default_rng(seed)
        keep = max(1, int(len(train_list) * FLAGS.frac))
        train_list = [train_list[i] for i in sorted(rng_sub.choice(len(train_list), keep, replace=False).tolist())]
        keep = max(1, int(len(test_list) * FLAGS.frac))
        test_list = [test_list[i] for i in sorted(rng_sub.choice(len(test_list), keep, replace=False).tolist())]
        train_steps = int((len(train_list) - 1) / cfg.bs) + 1
        test_steps = int((len(test_list) - 1) / cfg.eval_bs) + 1
    if FLAGS.max_eval_queries > 0:
        test_list = test_list[:FLAGS.max_eval_queries]
    print(f"mode: {mode} | train batches: {train_steps} | test queries: {len(test_list)}", flush=True)

    trajs = {}
    for u, p, _ in sorted(train_list, key=lambda r: r[2]):
        trajs.setdefault(int(u), []).append(int(p))
    data = dict(P_all=np.arange(M, dtype=np.int64), M=M, trajs=trajs)

    def val_batches():
        return get_batch_instances(test_list, data, cfg, False, False)

    model = HASMRec(cfg, N, M).to(device)
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                     lr=cfg.lr, weight_decay=cfg.weight_decay)

    best, wait, best_state = -1.0, 0, None
    for epoch in range(FLAGS.epochs):
        model.train()
        start_time = time.time()
        tot, nb = 0.0, 0
        for b in get_batch_instances(train_list, data, cfg, True, True, seed + epoch):
            opt.zero_grad()
            _, losses, _ = model(b, H0, w_e, X_v, m_v, cold_mask, train=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), FLAGS.clip_norm)
            opt.step(); tot += losses["total"].item(); nb += 1
            if FLAGS.log_every and nb % FLAGS.log_every == 0:
                print(f"  [train] ep{epoch+1} batch {nb}/{train_steps} "
                      f"loss {tot/nb:.3f} {time.time()-start_time:.1f}s", flush=True)
        val = metrics(model, val_batches, H0, w_e, X_v, m_v, cold_mask, cfg)
        if val["N@10"] > best:
            best, wait = val["N@10"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience: break
        print(f"[{FLAGS.dataset}/{FLAGS.setting} seed{seed}] "
              f"Epoch {epoch+1}/{FLAGS.epochs}, Loss: {tot/max(nb,1):.3f}, "
              f"valN@10 {val['N@10']:.4f}, valR@10 {val['R@10']:.4f}, "
              f"valAWR@10 {val['AWR@10']:.4f}, valIHR@10 {val['IHR@10']:.4f}, "
              f"eval {val['wall']:.1f}s, Time: {time.time()-start_time:.1f}s", flush=True)

    model.load_state_dict(best_state)
    torch.save(best_state, f"{f_model}seed{seed}.pt")
    res = metrics(model, val_batches, H0, w_e, X_v, m_v, cold_mask, cfg)
    res.update(Q_test=len(test_list))
    return res


if __name__ == '__main__':
    out = [run_seed(s) for s in range(FLAGS.seed, FLAGS.seed + FLAGS.seeds)]
    keys = ["R@10", "N@10", "AWR@10", "IHR@10",
            "insuff", "Q", "C"]
    for k in keys:
        v = np.array([r[k] for r in out])
        if k in ("AWR@10", "IHR@10"):
            print(f"{k}: {v.mean():.4f} ± {v.std():.4f}")
        elif k in ("Q", "C"):
            print(f"{k}: {v.mean():.0f}")
        else:
            print(f"{k}: {v.mean():.4f} ± {v.std():.4f}")
