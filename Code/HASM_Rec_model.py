import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

device = torch.device("cpu")

def build_initial_hypergraph(phi, trajs, N, M, cfg, train_poi, device=device):
    phi = torch.as_tensor(phi, dtype=torch.float, device=device)
    pn = F.normalize(phi, dim=-1)
    sim = pn @ pn.t()
    sim.fill_diagonal_(-1.0)
    edges = []
    for i in range(M):
        k = min(cfg.TopK, M - 1)
        if k <= 0:
            continue
        vals, idx = torch.topk(sim[i], k)
        keep = idx[vals >= cfg.tau_s].tolist()
        edges.append([N + i] + [N + j for j in keep])
    windows = [(u, tuple(tr[r:r + cfg.win]))
               for u, tr in trajs.items() for r in range(len(tr) - cfg.win + 1)]
    cnt = Counter(w for _, w in windows)
    cmax = max(cnt.values()) if cnt else 1
    for u, win in windows:
        if (cnt[win] / cmax) >= cfg.tau_b:
            edges.append([u] + [N + p for p in win])
    rows, cols = [], []
    for e, nodes in enumerate(edges):
        for v in set(nodes):
            rows.append(v); cols.append(e)
    idx = torch.tensor([rows, cols], dtype=torch.long, device=device)
    H0 = torch.sparse_coo_tensor(idx, torch.ones(len(rows), device=device),
                                 (N + M, max(len(edges), 1))).coalesce()
    return H0, torch.ones(max(len(edges), 1), device=device)


# M1 refinement
class AHP(nn.Module):
    def __init__(self, d_h, d_att):
        super().__init__()
        self.W_a = nn.Linear(d_h, d_att)
        self.w_a = nn.Linear(d_att, 1, bias=False)

    def forward(self, H0, w_e, X_v, tau):
        deg_e = torch.sparse.sum(H0, dim=0).to_dense()
        x_e = torch.sparse.mm(H0.transpose(0, 1), X_v) / deg_e.clamp(min=1).unsqueeze(-1)
        alpha = torch.sigmoid(self.w_a(F.leaky_relu(self.W_a(x_e)))).squeeze(-1)
        w_ref = w_e * alpha
        keep = (alpha >= tau).float()
        i, val = H0.indices(), H0.values()
        H_ref = torch.sparse_coo_tensor(i, val * keep[i[1]], H0.shape).coalesce()
        Dv = torch.sparse.mm(H_ref, w_ref.unsqueeze(1)).squeeze(-1)
        return H_ref, w_ref, Dv, deg_e, alpha


def hg_norm(H_ref, w_ref, Dv, De):
    i, val = H_ref.indices(), H_ref.values()
    dv = Dv[i[0]].clamp(min=1e-8).pow(-0.5)
    de = De[i[1]].clamp(min=1e-8).pow(-0.5)
    wv = w_ref[i[1]].clamp(min=1e-8).pow(0.5)
    return torch.sparse_coo_tensor(i, val * dv * de * wv, H_ref.shape).coalesce()


def neighbor_mean(H_ref, Z):
    S = torch.sparse.mm(H_ref, torch.sparse.mm(H_ref.transpose(0, 1), Z))
    one = torch.ones(Z.shape[0], 1, device=Z.device)
    cnt = torch.sparse.mm(H_ref, torch.sparse.mm(H_ref.transpose(0, 1), one))
    self_cnt = torch.sparse.sum(H_ref, dim=1).to_dense().unsqueeze(-1)
    return (S - Z * self_cnt) / (cnt - self_cnt).clamp(min=1.0)


# M2: Gated-HGCN
class GatedHGCN(nn.Module):
    def __init__(self, d_h, L=2, dropout=0.2):
        super().__init__()
        self.Theta = nn.ModuleList([nn.Linear(d_h, d_h, bias=False) for _ in range(L)])
        self.W_com = nn.Linear(d_h + 1, d_h)
        self.b_sup = nn.Parameter(torch.tensor(1.0))
        self.beta_sup = nn.Parameter(torch.tensor(1.0))
        self.drop = nn.Dropout(dropout)

    def _prop(self, Hn, Z, l):
        return F.selu(torch.sparse.mm(Hn, torch.sparse.mm(Hn.transpose(0, 1), self.Theta[l](Z))))

    def _dual_gate(self, H_ref, Z1, m_v, cold_mask):
        r_v = 1.0 - m_v.mean(-1, keepdim=True)
        Delta = neighbor_mean(H_ref, Z1)
        G_com = torch.sigmoid(self.W_com(torch.cat([Z1, r_v], -1)))
        d_v = (Z1 - Delta).norm(dim=-1, keepdim=True)
        G_sup = torch.sigmoid(self.b_sup - self.beta_sup * d_v)
        G_com = G_com.clone(); G_sup = G_sup.clone()
        G_com[cold_mask] = 1.0; G_sup[cold_mask] = 1.0
        return G_com * Delta + G_sup * Z1

    def forward(self, H_ref, w_ref, Dv, De, X_v, m_v, cold_mask, two_views=True):
        Hn = hg_norm(H_ref, w_ref, Dv, De)
        Z = self._prop(Hn, X_v, 0)
        stab = X_v.new_zeros(())
        if two_views:
            Za = self._prop(Hn, X_v * self.drop(torch.ones_like(X_v)), 0)
            Zb = self._prop(Hn, X_v * self.drop(torch.ones_like(X_v)), 0)
            stab = (Za - Zb).pow(2).sum(-1).mean()
        Z = self._dual_gate(H_ref, Z, m_v, cold_mask)
        Z = self._prop(Hn, Z, 1)
        cold_emb = F.selu(self.Theta[0](X_v[cold_mask]))
        Z_hat = Z.clone()
        Z_hat[cold_mask] = cold_emb
        return Z_hat, stab


# M3: selective state-space encoder
class A2Mamba(nn.Module):
    def __init__(self, d_h, dropout=0.2):
        super().__init__()
        self.psi = nn.Linear(6, d_h)
        self.W_g = nn.Linear(3, d_h)
        self.W_x = nn.Linear(d_h, d_h)
        self.W_h = nn.Linear(d_h, d_h)
        self.dt_proj = nn.Linear(d_h, d_h)
        self.B_proj = nn.Linear(d_h, d_h)
        self.C_proj = nn.Linear(d_h, d_h)
        self.in_proj = nn.Linear(d_h, d_h)
        self.A_log = nn.Parameter(torch.randn(d_h))
        self.b_y = nn.Parameter(torch.zeros(d_h))
        self.drop = nn.Dropout(dropout)

    def forward(self, Z_u, Z_p_all, seq_poi, seq_mask):
        x_t = self.W_x(Z_p_all[seq_poi])
        xt = self.drop(x_t) * seq_mask.unsqueeze(-1)
        h = self.W_h(Z_u)
        dt = F.softplus(self.dt_proj(xt)) * seq_mask.unsqueeze(-1)
        A_bar = torch.exp(-dt * F.softplus(self.A_log))
        B_bar = dt * self.B_proj(xt)
        C_t = self.C_proj(xt)
        u_t = self.in_proj(xt)
        ys = []
        for t in range(xt.shape[1]):
            h = A_bar[:, t] * h + B_bar[:, t] * u_t[:, t]
            ys.append(C_t[:, t] * h + self.b_y)
        return h, torch.stack(ys, 1)


# M4: fusion
class FeasibilityScorer(nn.Module):
    def __init__(self, d_h, lam_s, lam_d, alpha, beta=0.0, delta=0.5):
        super().__init__()
        self.lam_s = nn.Parameter(torch.tensor(lam_s))
        self.lam_d = nn.Parameter(torch.tensor(lam_d))
        self.head = nn.Sequential(nn.Linear(2 * d_h + 3, d_h), nn.ReLU(), nn.Linear(d_h, 1))
        self.alpha = alpha
        self.beta, self.delta = beta, delta

    def forward(self, Z_u, Z_p_all, poi_cand, h_T, pos_idx=0, stab=None):
        Ze = Z_p_all[poi_cand]
        S_sc = (Z_u.unsqueeze(1) * Ze).sum(-1)
        S_dc = (h_T.unsqueeze(1) * Ze).sum(-1)
        s = self.lam_s * S_sc + self.lam_d * S_dc
        pred = F.softmax(s, dim=-1)
        losses = {"rec": -torch.log(pred[:, pos_idx] + 1e-8).sum()}
        losses["stab"] = stab if stab is not None else pred.new_zeros(())
        losses["ac"] = pred.new_zeros(())            # L_ac disabled
        losses["total"] = losses["rec"] + self.alpha * losses["stab"]
        return pred, losses

    def score_full(self, Z_u, Z_p_all, h_T, poi_cand, topN=10):
        s_all = self.lam_s * (Z_u @ Z_p_all.T) + self.lam_d * (h_T @ Z_p_all.T)
        s = torch.gather(s_all, 1, poi_cand)
        pred = F.softmax(s, dim=-1)
        tk = torch.topk(pred, topN, dim=-1).indices
        return pred, tk

class HASMRec(nn.Module):
    def __init__(self, cfg, N, M):
        super().__init__()
        self.cfg, self.N, self.M = cfg, N, M
        self.ahp = AHP(cfg.d_h, cfg.d_h)
        self.hgcn = GatedHGCN(cfg.d_h, L=cfg.L, dropout=cfg.dropout)
        self.mamba = A2Mamba(cfg.d_h, dropout=cfg.dropout)
        self.scorer = FeasibilityScorer(cfg.d_h, cfg.lam_s, cfg.lam_d,
                                        cfg.alpha, getattr(cfg, "beta", 0.0),
                                        getattr(cfg, "delta", 0.5))

    def _encode(self, H0, w_e, X_v, m_v, cold_mask, two_views):
        H_ref, w_ref, Dv, De, alpha = self.ahp(H0, w_e, X_v, self.cfg.tau)
        Z_hat, stab = self.hgcn(H_ref, w_ref, Dv, De, X_v, m_v, cold_mask,
                                two_views=two_views)
        return Z_hat[:self.N], Z_hat[self.N:], stab, alpha

    def forward(self, batch, H0, w_e, X_v, m_v, cold_mask, train=True):
        Z_u_all, Z_p_all, stab, alpha = self._encode(H0, w_e, X_v, m_v,
                                                     cold_mask, two_views=train)
        Z_u = Z_u_all[batch["user"]]
        h_T, y_t = self.mamba(Z_u, Z_p_all, batch["seq_poi"], batch["seq_mask"])
        pred, losses = self.scorer(Z_u, Z_p_all, batch["poi_cand"], h_T,
                                   pos_idx=batch.get("pos_idx", 0),
                                   stab=stab if train else None)
        return pred, losses, {"alpha": alpha, "h_T": h_T, "y_t": y_t}

    def encode_eval(self, H0, w_e, X_v, m_v, cold_mask):
        with torch.no_grad():
            return self._encode(H0, w_e, X_v, m_v, cold_mask, two_views=False)[:2]

    def eval_forward(self, b, Z_u_all, Z_p_all, m_v, topN=10):
        with torch.no_grad():
            Z_u = Z_u_all[b["user"]]
            h_T, _ = self.mamba(Z_u, Z_p_all, b["seq_poi"], b["seq_mask"])
            pred, tk = self.scorer.score_full(Z_u, Z_p_all, h_T, b["poi_cand"], topN)
            cand = torch.gather(b["poi_cand"], 1, tk)
            Ze = Z_p_all[cand]
            zu = Z_u.unsqueeze(1).expand_as(Ze)
            ctx = m_v[self.N + cand]
            q = torch.sigmoid(self.scorer.head(
                torch.cat([zu, Ze, ctx], -1))).squeeze(-1)
            return pred, tk, q
