"""Hyperbolic knowledge-graph embedding baselines (Step 79b), written from the papers, plain PyTorch.

  MuRP  Balazevic, Allen & Hospedales, "Multi-relational Poincare Graph Embeddings", NeurIPS 2019.
        score(h, r, t) = -d(exp0(R_r * log0(h)), t (+) r_r)^2 + b_h + b_t,  Poincare ball, c = 1
  RotH  Chami et al., "Low-Dimensional Hyperbolic Knowledge Graph Embeddings", ACL 2020.
        score(h, r, t) = -d_cr(Rot_r(h) (+) r_r, t)^2 + b_h + b_t,  learned curvature c_r per relation,
        Rot_r = block-diagonal Givens rotations

Both are lookup-table (transductive) models: one learned vector per entity ID. Entity parameters live in the
tangent space at the origin and are mapped onto the ball with exp0 (the parametrisation of Chami et al.'s
KGEmb code), so plain Adam is enough. Training: each (h, r, t) against 50 random tails, softmax cross-entropy;
inverse relations are added by the caller so heads are predicted too.
"""
import math

import torch
import torch.nn.functional as F

MIN_NORM = 1e-15


def artanh(x):
    x = x.clamp(-1 + 1e-7, 1 - 1e-7)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def expmap0(u, c):
    sc = c ** 0.5
    n = u.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)
    return torch.tanh(sc * n) * u / (sc * n)


def project(x, c, eps=1e-5):
    """keep points strictly inside the ball of radius 1/sqrt(c)"""
    n = x.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)
    mx = (1 - eps) / c ** 0.5
    return torch.where(n > mx, x / n * mx, x)


def mobius_add(x, y, c):
    xy = (x * y).sum(-1, keepdim=True)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    den = 1 + 2 * c * xy + c ** 2 * x2 * y2
    return num / den.clamp_min(MIN_NORM)


def dist(x, y, c):
    """Poincare distance, broadcasting over leading dims; c is a float or shaped like x[..., :1]"""
    sc = c ** 0.5
    return (2 / sc * artanh(sc * mobius_add(-x, y, c).norm(dim=-1, keepdim=True))).squeeze(-1)


def givens(r, x):
    """rotate consecutive coordinate pairs of x by the angles encoded in r (Chami et al.)"""
    g = r.view(*r.shape[:-1], -1, 2)
    g = g / g.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)
    xx = x.view(*x.shape[:-1], -1, 2)
    out = g[..., :1] * xx + g[..., 1:] * torch.cat([-xx[..., 1:], xx[..., :1]], -1)
    return out.view(x.shape)


class KGE(torch.nn.Module):
    def __init__(self, kind, n_ent, n_rel, dim=32, init=1e-3):
        super().__init__()
        assert kind in ("murp", "roth") and dim % 2 == 0
        self.kind = kind
        self.ent = torch.nn.Parameter(init * torch.randn(n_ent, dim))
        self.bias = torch.nn.Parameter(torch.zeros(n_ent))
        self.rel = torch.nn.Parameter(init * torch.randn(n_rel, dim))          # translation (tangent)
        if kind == "murp":
            self.diag = torch.nn.Parameter(1 + init * torch.randn(n_rel, dim))  # R_r
        else:
            self.rot = torch.nn.Parameter(2 * torch.rand(n_rel, dim) - 1)      # Givens angles
            self.curv = torch.nn.Parameter(torch.zeros(n_rel, 1))              # c_r = softplus(.)

    def c(self, r):
        if self.kind == "murp":
            return torch.ones(len(r), 1, device=r.device)
        return F.softplus(self.curv[r]) + 1e-3

    def query(self, h, r):
        """the moved head on relation r's ball, shape (B, dim), and that ball's curvature (B, 1)"""
        c = self.c(r)
        if self.kind == "murp":
            q = expmap0(self.diag[r] * self.ent[h], c)
        else:
            q = expmap0(givens(self.rot[r], self.ent[h]), c)
        return project(mobius_add(project(q, c), project(expmap0(self.rel[r], c), c), c), c), c

    def score(self, h, r, t):
        """h, r: (B,); t: (B,) or (B, K). Returns (B,) or (B, K)."""
        q, c = self.query(h, r)                       # (B, dim), (B, 1)
        if t.dim() == 1:
            tt = project(expmap0(self.ent[t], c), c)
            return -dist(q, tt, c) ** 2 + self.bias[h] + self.bias[t]
        c3 = c.unsqueeze(1)                           # (B, 1, 1)
        tt = project(expmap0(self.ent[t], c3), c3)    # (B, K, dim)
        return -dist(q.unsqueeze(1), tt, c3) ** 2 + self.bias[h].unsqueeze(1) + self.bias[t]

    def points(self, r=0):
        """entity points on the ball of relation r (MuRP: the c = 1 ball), and that curvature"""
        with torch.no_grad():
            c = self.c(torch.tensor([r], device=self.ent.device))
            return project(expmap0(self.ent, c), c), float(c)


def train(kind, triples, n_ent, n_rel, dim=32, epochs=200, bs=1024, nneg=50, lr=5e-3, seed=0, log=print,
          device="cuda", reg=1e-4, eval_fn=None, eval_every=0):
    """triples: LongTensor (N, 3) of (h, r, t), inverse relations already included"""
    torch.manual_seed(seed)
    m = KGE(kind, n_ent, n_rel, dim).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    T = triples.to(device)
    best = (-math.inf, None)
    for ep in range(epochs):
        perm = torch.randperm(len(T), device=device)
        tot = 0.0
        for s in range(0, len(T), bs):
            b = T[perm[s:s + bs]]
            neg = torch.randint(0, n_ent, (len(b), nneg), device=device)
            cand = torch.cat([b[:, 2:], neg], 1)
            sc = m.score(b[:, 0], b[:, 1], cand)
            loss = F.cross_entropy(sc, torch.zeros(len(b), dtype=torch.long, device=device))
            loss = loss + reg * (m.ent[b[:, 0]].pow(2).sum(-1).mean() + m.ent[b[:, 2]].pow(2).sum(-1).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        msg = f"{kind} epoch {ep}: loss {tot / len(T):.4f}"
        if eval_fn is not None and eval_every and (ep + 1) % eval_every == 0:
            v = eval_fn(m)
            msg += f"  val {v:.4f}"
            if v > best[0]:
                best = (v, {k: x.detach().clone() for k, x in m.state_dict().items()})
        if ep % 10 == 0 or ep == epochs - 1:
            log(msg)
    if best[1] is not None:
        m.load_state_dict(best[1])
        log(f"{kind}: kept the epoch with best val {best[0]:.4f}")
    return m
