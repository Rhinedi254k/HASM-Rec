import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

device = torch.device("cpu")


# M1 AHP
class AHP(nn.Module):
    def __init__(self, d_h, d_att):
        super().__init__()
        self.W_a = nn.Linear(d_h, d_att)
        self.w_a = nn.Linear(d_att, 1, bias=False)

    def forward(self, H0, w_e, X_v, tau):
        deg_e = torch.sparse.sum(H0, dim=0).to_dense()                    # d_e(e)
        x_e = torch.sparse.mm(H0.transpose(0, 1), X_v) / deg_e.clamp(min=1).unsqueeze(-1)  # (1)
        alpha = torch.sigmoid(self.w_a(F.leaky_relu(self.W_a(x_e)))).squeeze(-1)       # (1)
        w_ref = w_e * alpha                                                # (2)
        keep = (alpha >= tau).float()                                       # (3)
        i, val = H0.indices(), H0.values()
        H_ref = torch.sparse_coo_tensor(i, val * keep[i[1]], H0.shape).coalesce()
        Dv = torch.sparse.mm(H_ref, w_ref.unsqueeze(1)).squeeze(-1)        # sum_e w_ref H(v,e)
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
        # [HASM] cold nodes: G_com maximised, G_sup = 1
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


# M3: A2-Mamba + AGU
class A2Mamba(nn.Module):
    def __init__(self, d_h, dropout=0.2):
        super().__init__()
        self.psi = nn.Linear(6, d_h)
        self.W_x = nn.Linear(2 * d_h, d_h)
        self.W_g = nn.Linear(3, d_h)
        self.W_h = nn.Linear(d_h, d_h)
        self.dt_proj = nn.Linear(d_h, d_h)
        self.B_proj = nn.Linear(d_h, d_h)
        self.C_proj = nn.Linear(d_h, d_h)
        self.in_proj = nn.Linear(d_h, d_h)
        self.A_log = nn.Parameter(torch.randn(d_h))
        self.b_y = nn.Parameter(torch.zeros(d_h))
        self.drop = nn.Dropout(dropout)

    def forward(self, Z_u, Z_p_all, seq_poi, A_p_seq, A_seq_mask, A_u_p_t_t, seq_mask):
        if A_seq_mask is None:
            A_seq_mask = torch.ones_like(A_p_seq)
        x_t = self.W_x(torch.cat([Z_p_all[seq_poi], self.psi(torch.cat([A_p_seq, A_seq_mask], -1))], -1))
        g_t = torch.sigmoid(self.W_g(A_u_p_t_t))
        xt = self.drop(x_t * g_t) * seq_mask.unsqueeze(-1)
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
        y_t = torch.stack(ys, 1)
        return h, y_t


# M4: Feasibility Rec
class FeasibilityScorer(nn.Module):
    def __init__(self, d_h, lam_s, lam_d, alpha, beta, delta=0.5):
        super().__init__()
        self.lam_s = nn.Parameter(torch.tensor(lam_s))
        self.lam_d = nn.Parameter(torch.tensor(lam_d))
        self.head = nn.Sequential(nn.Linear(2 * d_h + 3, d_h), nn.ReLU(), nn.Linear(d_h, 1))
        self.alpha, self.beta, self.delta = alpha, beta, delta

    def forward(self, Z_u, Z_p_all, poi_cand, h_T, A_u_p_t, I_ac,
                pos_idx=0, y_ac=None, stab=None):
        Ze = Z_p_all[poi_cand]
        S_sc = (Z_u.unsqueeze(1) * Ze).sum(-1)
        S_dc = (h_T.unsqueeze(1) * Ze).sum(-1)
        s = self.lam_s * S_sc + self.lam_d * S_dc
        s_hard = s.masked_fill(I_ac == 0, -1e9)
        pred = F.softmax(s_hard, dim=-1)
        zu = Z_u.unsqueeze(1).expand_as(Ze)
        q = torch.sigmoid(self.head(torch.cat([zu, Ze, A_u_p_t], -1))).squeeze(-1)
        losses = {"rec": -torch.log(pred[:, pos_idx] + 1e-8).sum()}
        losses["ac"] = (F.binary_cross_entropy(q, y_ac, reduction="sum")
                        if y_ac is not None else q.new_zeros(()))
        losses["stab"] = stab if stab is not None else q.new_zeros(())
        losses["total"] = (losses["rec"] + self.alpha * losses["stab"]
                           + self.beta * losses["ac"])
        return pred, q, losses


# HASM-Rec
class HASMRec(nn.Module):
    def __init__(self, cfg, N, M):
        super().__init__()
        self.cfg, self.N, self.M = cfg, N, M
        self.ahp = AHP(cfg.d_h, cfg.d_h)
        self.hgcn = GatedHGCN(cfg.d_h, L=cfg.L, dropout=cfg.dropout)
        self.mamba = A2Mamba(cfg.d_h, dropout=cfg.dropout)
        self.scorer = FeasibilityScorer(cfg.d_h, cfg.lam_s, cfg.lam_d,
                                        cfg.alpha, cfg.beta, cfg.delta)

    def forward(self, batch, H0, w_e, X_v, m_v, cold_mask, train=True):
        H_ref, w_ref, Dv, De, alpha = self.ahp(H0, w_e, X_v, self.cfg.tau)
        Z_hat, stab = self.hgcn(H_ref, w_ref, Dv, De, X_v, m_v, cold_mask, two_views=train)
        Z_u_all, Z_p_all = Z_hat[:self.N], Z_hat[self.N:]
        Z_u = Z_u_all[batch["user"]]
        h_T, y_t = self.mamba(Z_u, Z_p_all, batch["seq_poi"], batch["A_p_seq"],
                              batch.get("A_seq_mask"), batch["A_u_p_t_t"], batch["seq_mask"])
        pred, q, losses = self.scorer(Z_u, Z_p_all, batch["poi_cand"], h_T,
                                      batch["A_u_p_t"], batch["I_ac"],
                                      pos_idx=batch.get("pos_idx", 0),
                                      y_ac=batch.get("y_ac") if train else None,
                                      stab=stab if train else None)
        return pred, q, losses, {"alpha": alpha, "H_ref": H_ref, "h_T": h_T, "y_t": y_t}
