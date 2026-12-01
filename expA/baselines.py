"""Experiment A, external baselines (non-hyperbolic and graph neural networks), scored on exactly the same queries,
candidates and filtering as evaluate.py (its queries() and ranks()), written into the same results.json.

  sbert  zero-shot sentence encoder (sentence-transformers/all-MiniLM-L12-v2, cosine): description vs class label,
         description vs "r some B". No training: the floor.
  bienc  Euclidean bi-encoder: the same encoder fine-tuned with InfoNCE on exactly the rows K-Ont + ancestor rows is
         trained on (type rows with their negatives, TBox replay, relation facts as description vs "r some B"),
         same steps and batch. The geometry control: K-Ont's information, flat cosine space. (A classifier head was
         the first plan; it cannot score a class with no training individual, so the bi-encoder replaces it.)
  rgcn   R-GCN (Schlichtkrull et al. 2018), the original model on AIFB and MUTAG: featureless relational graph
         network over training facts + subclass edges, DistMult decoder, type = one more relation. Per-name:
         seen individuals only.
  sage   GraphSAGE (Hamilton et al. 2017, mean aggregator) on frozen all-MiniLM-L12-v2 text features (descriptions
         for individuals, labels for classes and named targets), DistMult decoder. Inductive: an unseen individual
         is a node with its text and no edges (all its facts are queries).
  joie   JOIE (Hao et al. 2019; TransE instance view, hierarchy-aware ontology view, cross-view transformation):
         the joint class/individual embedding. Per-name: seen individuals only.

Training facts are the ones the K-Ont arms see (train.training_facts). Graph models train on stated types only, so
their "type inference, seen" set is a real inference test; text models get the closure (as K-Ont + ancestor rows).
Graph models pick dimension (64/128), learning rate (1e-2/3e-3) and stopping step on 5% of their own training facts; the inductive ones on the
validation individuals, as the OnT-family arms choose lambda.

    .venv/Scripts/python.exe expA/baselines.py --dataset aifb --method rgcn --seed 0
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "expA")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import SEQ, BATCH, ancestors, training_facts, build_rows  # noqa: E402
from evaluate import queries, summ  # noqa: E402


def ranks(S, true_idx, filt):
    """evaluate.ranks, but robust for models that can tie: NaN counts as worst and ties count half (mean rank),
    so a collapsed model cannot score rank 1 by tying everything. Identical to evaluate.ranks without ties."""
    S = torch.nan_to_num(S.float(), nan=-float("inf"))
    out = []
    for k in range(S.shape[0]):
        s = S[k].clone()
        t = s[true_idx[k]].clone()
        if filt[k]:
            s[list(filt[k])] = -float("inf")
        s[true_idx[k]] = -float("inf")
        out.append(int((s > t).sum().item()) + 1 + 0.5 * int((s == t).sum().item()) if t > -float("inf") else S.shape[1])
    return out

SBERT = "sentence-transformers/all-MiniLM-L12-v2"
DEV = "cuda"
MODE = {"sbert": "desc", "bienc": "desc", "sage": "desc", "rgcn": "name", "joie": "name",
        "euc_ont": "desc", "hyp_sb": "desc", "hyp_ont": "desc", "euc32": "desc", "hyp32": "desc",
        "transe": "name", "rotate": "name", "complex": "name", "compgcn": "name", "gat": "desc"}
KGES = {"transe", "rotate", "complex"}
PER_NAME = {"rgcn", "joie", "compgcn"} | KGES
TYPE = "__type__"


# ----------------------------------------------------------------------------------------------- shared evaluation
def evaluate(G, Q, true_t, allrel, pools, score_types, score_rels, seen_only):
    """score_types(inds) -> [n, C] over sorted classes; score_rels(inds, r) -> [n, len(pools[r])]"""
    classes = sorted(G["classes"])
    cix = {c: k for k, c in enumerate(classes)}
    res = {}
    for (task, setting), qs in Q.items():
        if setting == "val" or (seen_only and setting != "seen"):
            continue
        res[f"{task}|{setting}"] = run_queries(task, qs, cix, true_t, allrel, pools, score_types, score_rels)
    return res


def run_queries(task, qs, cix, true_t, allrel, pools, score_types, score_rels, rr_only=False):
    with torch.no_grad():
        if task != "T2":
            rk = []
            for s in range(0, len(qs), 512):
                b = qs[s:s + 512]
                S = score_types([q[0] for q in b])
                rk += ranks(S, [cix[q[3]] for q in b], [{cix[c] for c in true_t[q[0]] if c != q[3]} for q in b])
        else:
            rk = [0] * len(qs)
            by = collections.defaultdict(list)
            for n, q in enumerate(qs):
                by[q[1]].append(n)
            for r, ns in by.items():
                ix = {kt: j for j, kt in enumerate(pools[r])}
                for s in range(0, len(ns), 512):
                    b = ns[s:s + 512]
                    S = score_rels([qs[n][0] for n in b], r)
                    tr = [ix[(qs[n][2], qs[n][3])] for n in b]
                    fl = [{ix[kt] for kt in allrel[(qs[n][0], r)] if kt != (qs[n][2], qs[n][3])} for n in b]
                    for n, x in zip(b, ranks(S, tr, fl)):
                        rk[n] = x
    if rr_only:
        return float(np.mean([1 / x for x in rk])) if rk else 0.0
    return {**summ(rk), "_rr": [round(1 / x, 5) for x in rk]}


def val_metric(G, Q, true_t, allrel, pools, st, sr):
    cix = {c: k for k, c in enumerate(sorted(G["classes"]))}
    key = ("T1", "val") if ("T1", "val") in Q else ("T2", "val")
    return run_queries(key[0], Q[key], cix, true_t, allrel, pools, st, sr, rr_only=True)


# ----------------------------------------------------------------------------------------------- text encoders
ONT0 = "Hui97/OnT-MiniLM-L12-galen"
# geometry decision test: same code, rows, steps, loss (InfoNCE, 31 in-batch + 1 hard negative); only the space
# (and, as a control, the start checkpoint and the dimension) changes. bienc = euc / SBERT start / 384.
GEO = {"bienc": ("euc", SBERT, None), "euc_ont": ("euc", ONT0, None), "hyp_sb": ("hyp", SBERT, None),
       "hyp_ont": ("hyp", ONT0, None), "euc32": ("euc", SBERT, 32), "hyp32": ("hyp", SBERT, 32)}
LGRID = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]


class Enc(nn.Module):
    """mean-pooled MiniLM. euc: unit vectors, cosine. hyp: HiT/OnT's convention, the pooled vector itself is the
    point in the Poincare ball of curvature 1/d circumscribing the encoder's output (d = output dimension)."""

    def __init__(self, maxlen, base=SBERT, geo="euc", dim=None):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(base)
        self.m = AutoModel.from_pretrained(base).to(DEV)
        self.maxlen, self.geo = maxlen, geo
        self.proj = nn.Linear(384, dim, bias=False).to(DEV) if dim else None
        if self.proj is not None:
            nn.init.normal_(self.proj.weight, std=1 / math.sqrt(384))
        self.d = dim or 384
        self.c = 1.0 / self.d
        self.log_s = nn.Parameter(torch.zeros((), device=DEV))   # hyperbolic logit scale (learned)

    def forward(self, texts):
        t = self.tok(list(texts), padding=True, truncation=True, max_length=self.maxlen, return_tensors="pt").to(DEV)
        h = self.m(**t).last_hidden_state
        m = t["attention_mask"].unsqueeze(-1).float()
        u = (h * m).sum(1) / m.sum(1).clamp_min(1e-9)
        if self.proj is not None:
            u = self.proj(u)
        if self.geo == "euc":
            return F.normalize(u, dim=-1)
        r = (1 - 1e-4) / math.sqrt(self.c)                            # stay inside the ball
        n = u.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return u * torch.clamp(r / n, max=1.0)

    def dist(self, X, Y):
        c = self.c
        nx, ny = (X * X).sum(-1), (Y * Y).sum(-1)
        sq = (nx.unsqueeze(1) + ny.unsqueeze(0) - 2 * X @ Y.T).clamp_min(0)
        den = (1 - c * nx).clamp_min(1e-9).unsqueeze(1) * (1 - c * ny).clamp_min(1e-9).unsqueeze(0)
        return torch.acosh((1 + 2 * c * sq / den).clamp_min(1 + 1e-7)) / math.sqrt(c)

    def dist0(self, X):
        sc = math.sqrt(self.c)
        return 2 / sc * torch.atanh((sc * X.norm(dim=-1)).clamp(max=1 - 1e-6))

    def sim(self, X, Y, lam=0.0):
        """the geometry's own score: cosine, or OnT's -(d(x,y) + lam (d0(y) - d0(x)))"""
        if self.geo == "euc":
            return X @ Y.T
        return -(self.dist(X, Y) + lam * (self.dist0(Y).unsqueeze(0) - self.dist0(X).unsqueeze(1)))

    @torch.no_grad()
    def encode(self, texts, bs=256):
        self.eval()
        out = [self(texts[s:s + bs]) for s in range(0, len(texts), bs)]
        return torch.cat(out) if out else torch.zeros(0, self.d, device=DEV)


def target_text(G, kind, t):
    return G["classes"][t] if kind == "c" else t if kind == "l" else G["inds"][t]["desc"]


def text_scorers(G, pools, enc, lam=0.0, lam_r=None):
    lam_r = lam if lam_r is None else lam_r
    L, inds = G["classes"], G["inds"]
    C = enc.encode([L[c] for c in sorted(L)])
    P = {r: enc.encode([f"{r} some {target_text(G, k, t)}" for k, t in ts]) for r, ts in pools.items()}
    cache = {}

    def X(ids):
        miss = [i for i in ids if i not in cache]
        if miss:
            for i, e in zip(miss, enc.encode([inds[i]["desc"] for i in miss])):
                cache[i] = e
        return torch.stack([cache[i] for i in ids])
    return (lambda ids: enc.sim(X(ids), C, lam)), (lambda ids, r: enc.sim(X(ids), P[r], lam_r))


def train_bienc(G, ds, seed, Q, true_t, allrel, pools, method="bienc"):
    geo, base, dim = GEO[method]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows, ex, _, steps, _ = build_rows(ds, "kanc", seed)    # K-Ont + ancestor rows' exact rows and step budget
    pairs = [(e["Concept"], f"{e['role']} some {e['con']}") for e in ex]
    exnegs = [p[1] for p in pairs]
    enc = Enc(SEQ[ds], base, geo, dim)
    head = [p for p in [enc.log_s] + (list(enc.proj.parameters()) if enc.proj is not None else [])]
    opt = torch.optim.AdamW([{"params": enc.m.parameters(), "lr": 2e-5}, {"params": head, "lr": 1e-3}], weight_decay=0.01)
    warm = max(1, steps // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    rng.shuffle(pairs)

    def nce(a, p, n):
        A, Pp, N = enc(a), enc(p), enc(n)
        Y = torch.cat([Pp, N])
        if geo == "euc":
            logits = A @ Y.T * 20.0
            return F.cross_entropy(logits, torch.arange(len(a), device=DEV))
        logits = -enc.dist(A, Y) * enc.log_s.exp()
        centri = F.relu(0.5 + enc.dist0(Pp) - enc.dist0(A)).mean()        # HiT's centripetal term: parent nearer the origin
        return F.cross_entropy(logits, torch.arange(len(a), device=DEV)) + centri
    enc.train()
    t0 = time.time()
    for s in range(steps):
        b = rows[s * BATCH:(s + 1) * BATCH]
        loss = nce([r["child"] for r in b], [r["parent"] for r in b], [r["negative"][0] for r in b])
        if pairs:
            pb = [pairs[(s * BATCH + k) % len(pairs)] for k in range(BATCH)]
            loss = loss + nce([p[0] for p in pb], [p[1] for p in pb], [rng.choice(exnegs) for _ in pb])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.m.parameters()) + head, 1.0)
        opt.step()
        sch.step()
        enc.train()
        if s % 200 == 0:
            print(f"  step {s}/{steps} loss {loss.item():.3f} scale {enc.log_s.exp().item():.2f} {(time.time() - t0) / 60:.1f} min", flush=True)
    lam = lam_r = 0.0
    if geo == "hyp":     # OnT's centripetal weight, chosen on validation individuals, per task (types / relations)
        cix = {c: k for k, c in enumerate(sorted(G["classes"]))}
        pick = lambda task: max(LGRID, key=lambda g: run_queries(task, Q[(task, "val")], cix, true_t, allrel, pools,
                                                                  *text_scorers(G, pools, enc, g), rr_only=True))
        lam = pick("T1") if ("T1", "val") in Q else 0.0
        lam_r = pick("T2") if ("T2", "val") in Q else 0.0
    return enc, steps, (lam, lam_r)


# ----------------------------------------------------------------------------------------------- graph models
class Graph:
    """nodes: classes, named targets, individuals; edges: training facts (+ inverses) and subclass edges"""

    def __init__(self, G, seed, internal_val):
        L, P, inds = G["classes"], G["parents"], G["inds"]
        rng = random.Random(seed)
        self.nodes = [("c", c) for c in sorted(L)]
        lab = sorted({t for v in inds.values() for r, k, t in v["rels"] if k == "l"} |
                     {t for h in G["heldout"] if h[1] != "type" and h[2] == "l" for t in [h[3]]})
        self.nodes += [("l", t) for t in lab] + [("i", i) for i in sorted(inds)]
        self.ix = {n: k for k, n in enumerate(self.nodes)}
        self.ncls = len(L)
        facts = []
        for i, v, rels in training_facts(G):
            facts += [(("i", i), TYPE, ("c", c)) for c in v["types"]]
            facts += [(("i", i), r, (k, t)) for r, k, t in rels]
        facts = [(self.ix[h], r, self.ix[t]) for h, r, t in facts]
        rng.shuffle(facts)
        nv = max(1, len(facts) // 20) if internal_val else 0
        self.val, self.train = facts[:nv], facts[nv:]
        self.rels = sorted({r for _, r, _ in facts} | {r for v in inds.values() for r, _, _ in v["rels"]} | {TYPE})
        self.rix = {r: k for k, r in enumerate(self.rels)}
        sub = [(self.ix[("c", c)], "__sub__", self.ix[("c", p)]) for c, ps in P.items() for p in ps if c in L and p in L]
        self.sub = sub
        er = self.rels + ["__sub__"]
        erx = {r: k for k, r in enumerate(er)}
        e = [(h, erx[r], t) for h, r, t in self.train + sub]
        src = [h for h, _, _ in e] + [t for _, _, t in e]
        dst = [t for _, _, t in e] + [h for h, _, _ in e]
        rel = [r for _, r, _ in e] + [r + len(er) for _, r, _ in e]
        self.nrel_msg = 2 * len(er)
        self.src = torch.tensor(src, dtype=torch.long, device=DEV)
        self.dst = torch.tensor(dst, dtype=torch.long, device=DEV)
        self.erel = torch.tensor(rel, dtype=torch.long, device=DEV)
        deg = collections.Counter(zip(dst, rel))
        self.norm = torch.tensor([1.0 / deg[(d, r)] for d, r in zip(dst, rel)], device=DEV)
        dg = collections.Counter(dst)
        self.norm_all = torch.tensor([1.0 / dg[d] for d in dst], device=DEV)
        # candidate tails per relation for negative sampling
        self.cand = {TYPE: torch.arange(self.ncls, device=DEV)}
        tails = collections.defaultdict(set)
        for h, r, t in facts:
            tails[r].add(t)
        for v in inds.values():
            for r, k, t in v["rels"]:
                if (k, t) in self.ix:
                    tails[r].add(self.ix[(k, t)])
        for r, ts in tails.items():
            if r != TYPE:
                self.cand[r] = torch.tensor(sorted(ts), device=DEV)


class RGCN(nn.Module):
    """message-passing encoders with a DistMult decoder.
    rgcn: R-GCN (basis decomposition). sage: GraphSAGE mean aggregator. gat: graph attention (Velickovic et al.
    2018). compgcn: CompGCN (Vashishth et al. 2020; node * relation composition, direction-specific weights)."""

    def __init__(self, g, dim=128, bases=10, layers=2, feats=None, kind="rgcn"):
        super().__init__()
        self.g, self.kind = g, kind
        n = len(g.nodes)
        if feats is None:
            self.emb = nn.Parameter(torch.randn(n, dim) * 0.1)
            self.inp = None
        else:
            self.register_buffer("feats", feats)
            self.inp = nn.Linear(feats.shape[1], dim)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            L = nn.Module()
            if kind == "sage":
                L.s, L.nb = nn.Linear(dim, dim), nn.Linear(dim, dim, bias=False)
            elif kind == "gat":
                L.W = nn.Linear(dim, dim, bias=False)
                L.a_s, L.a_d = nn.Parameter(torch.randn(dim) * 0.1), nn.Parameter(torch.randn(dim) * 0.1)
            elif kind == "compgcn":
                L.Wi, L.Wo, L.Ws, L.Wr = (nn.Linear(dim, dim, bias=False) for _ in range(4))
            else:
                L.V = nn.Parameter(torch.randn(bases, dim, dim) / math.sqrt(dim))
                L.a = nn.Parameter(torch.randn(g.nrel_msg, bases) / math.sqrt(bases))
                L.W0 = nn.Linear(dim, dim)
            self.layers.append(L)
        if kind == "compgcn":
            self.z = nn.Parameter(torch.ones(g.nrel_msg + 1, dim) + 0.1 * torch.randn(g.nrel_msg + 1, dim))   # + self-loop
        self.R = nn.Parameter(torch.ones(len(g.rels), dim) + 0.1 * torch.randn(len(g.rels), dim))
        self.drop = nn.Dropout(0.2)

    def forward(self):
        g = self.g
        n = len(g.nodes)
        h = self.emb if self.inp is None else self.inp(self.feats)
        z = self.z if self.kind == "compgcn" else None
        for k, L in enumerate(self.layers):
            if self.kind == "sage":
                agg = torch.zeros_like(h).index_add_(0, g.dst, h[g.src] * g.norm_all.unsqueeze(1))
                out = L.s(h) + L.nb(agg)
            elif self.kind == "gat":
                Wh = L.W(h)
                src = torch.cat([g.src, torch.arange(n, device=DEV)])
                dst = torch.cat([g.dst, torch.arange(n, device=DEV)])
                e = F.leaky_relu((Wh[src] * L.a_s).sum(-1) + (Wh[dst] * L.a_d).sum(-1), 0.2)
                mx = torch.full((n,), -1e9, device=DEV).scatter_reduce(0, dst, e, "amax")
                w = (e - mx[dst]).exp()
                den = torch.zeros(n, device=DEV).index_add_(0, dst, w)
                out = torch.zeros_like(Wh).index_add_(0, dst, Wh[src] * (w / den[dst].clamp_min(1e-12)).unsqueeze(1))
            elif self.kind == "compgcn":
                half = g.nrel_msg // 2
                m = h[g.src] * z[g.erel]
                fwd = (g.erel < half).unsqueeze(1).float()
                m = fwd * L.Wi(m) + (1 - fwd) * L.Wo(m)
                agg = torch.zeros_like(h).index_add_(0, g.dst, m * g.norm_all.unsqueeze(1))
                out = (agg + L.Ws(h * z[-1])) / 2
                z = L.Wr(z)
            else:
                out = L.W0(h)
                hs = h[g.src]
                coef = L.a[g.erel] * g.norm.unsqueeze(1)          # E x B
                for b in range(L.V.shape[0]):
                    out = out.index_add(0, g.dst, (hs @ L.V[b]) * coef[:, b:b + 1])
            h = (out if k == len(self.layers) - 1 else self.drop(F.relu(out))) + (h if self.inp is not None else 0)
        return h

    def tri(self, H, h, r, t):
        q = H[h] * self.R[self.g.rix[r]]
        return (q.unsqueeze(1) * H[t]).sum(-1) if t.dim() == 2 else (q * H[t]).sum(-1)

    def score(self, H, hs, r, ts):
        return (H[hs] * self.R[self.g.rix[r]]) @ H[ts].T


class KGE(nn.Module):
    """classic per-name knowledge-graph embeddings; type is one more relation (to class nodes).
    transe: TransE (Bordes et al. 2013). rotate: RotatE (Sun et al. 2019). complex: ComplEx (Trouillon et al. 2016)."""
    GAMMA = 6.0

    def __init__(self, g, dim=128, kind="transe"):
        super().__init__()
        self.g, self.kind = g, kind
        self.emb = nn.Parameter(torch.randn(len(g.nodes), dim) * (0.1 if kind != "complex" else 0.05))
        self.Rv = nn.Parameter(torch.randn(len(g.rels), dim if kind != "rotate" else dim // 2) * 0.1)

    def forward(self):
        return self.emb

    def _q(self, H, h, r):
        R = self.Rv[self.g.rix[r]]
        x = H[h]
        if self.kind == "transe":
            return x + R
        d = x.shape[-1] // 2
        re, im = x[..., :d], x[..., d:]
        if self.kind == "rotate":
            cr, ci = torch.cos(R * math.pi), torch.sin(R * math.pi)
            return torch.cat([re * cr - im * ci, re * ci + im * cr], -1)
        rr, ri = R[:d], R[d:]
        return torch.cat([re * rr - im * ri, re * ri + im * rr], -1)     # complex: Re<h, r, conj t> = q . t

    def tri(self, H, h, r, t):
        q = self._q(H, h, r)
        T = H[t]
        if t.dim() == 2:
            q = q.unsqueeze(1)
        if self.kind == "complex":
            return (q * T).sum(-1)
        return self.GAMMA - (q - T).norm(dim=-1)

    def score(self, H, hs, r, ts):
        q = self._q(H, hs, r)
        if self.kind == "complex":
            return q @ H[ts].T
        return self.GAMMA - torch.cdist(q, H[ts])


class JOIE(nn.Module):
    def __init__(self, g, di=128, dc=64):
        super().__init__()
        self.g = g
        n = len(g.nodes)
        self.e = nn.Parameter(torch.randn(n, di) * 0.1)        # instance view (individuals, named / class targets)
        self.c = nn.Parameter(torch.randn(g.ncls, dc) * 0.1)   # ontology view
        self.r = nn.Parameter(torch.randn(len(g.rels), di) * 0.1)
        self.ha = nn.Linear(dc, dc)                            # hierarchy-aware: g(child) ~ parent
        self.ct = nn.Linear(di, dc)                            # cross-view transformation: f(e) ~ its class

    def type_score(self, hs, cs):
        f = torch.tanh(self.ct(self.e[hs]))
        return -torch.cdist(f, self.c[cs])

    def rel_score(self, hs, r, ts):
        return -torch.cdist(self.e[hs] + self.r[self.g.rix[r]], self.e[ts])


def train_graph(G, method, seed, Q, true_t, allrel, pools, feats=None, dim=128, lr=1e-2, max_steps=3000, every=100, patience=5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = Graph(G, seed, internal_val=method in PER_NAME)
    if method == "joie":
        model = JOIE(g, di=dim, dc=dim // 2).to(DEV)
    elif method in KGES:
        model = KGE(g, dim=dim, kind=method).to(DEV)
    else:
        model = RGCN(g, dim=dim, feats=feats, kind=method).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0 if method == "joie" else 1e-5)
    tr = g.train
    byrel = collections.defaultdict(list)
    for h, r, t in tr:
        byrel[r].append((h, t))
    byrel = {r: torch.tensor(v, device=DEV) for r, v in byrel.items()}
    sub = torch.tensor([(h, t) for h, _, t in g.sub], device=DEV) if g.sub else None
    K = 10

    def scorers(H):
        def st(ids):
            hs = torch.tensor([g.ix[("i", i)] for i in ids], device=DEV)
            return model.type_score(hs, torch.arange(g.ncls, device=DEV)) if method == "joie" else model.score(H, hs, TYPE, torch.arange(g.ncls, device=DEV))

        def sr(ids, r):
            hs = torch.tensor([g.ix[("i", i)] for i in ids], device=DEV)
            ts = torch.tensor([g.ix[kt] for kt in pools[r]], device=DEV)
            return model.rel_score(hs, r, ts) if method == "joie" else model.score(H, hs, r, ts)
        return st, sr

    def internal_mrr(H):
        if not g.val:
            return 0.0
        rr = []
        for h, r, t in g.val:
            cand = g.cand.get(r)
            if cand is None:
                continue
            hs = torch.tensor([h], device=DEV)
            if method == "joie":
                s = model.type_score(hs, cand) if r == TYPE else model.rel_score(hs, r, cand)
            else:
                s = model.score(H, hs, r, cand)
            pos = (cand == t).nonzero()
            if len(pos):
                sc = torch.nan_to_num(s[0], nan=-float("inf"))
                tv = sc[pos[0, 0]]
                rr.append(0.0 if not torch.isfinite(tv) else 1.0 / (1 + (sc > tv).sum().item() + 0.5 * ((sc == tv).sum().item() - 1)))
        return float(np.mean(rr)) if rr else 0.0

    best, best_state, bad, t0 = -1, None, 0, time.time()
    for step in range(1, max_steps + 1):
        model.train()
        H = None if method == "joie" else model()
        loss = 0
        for r, ht in byrel.items():
            b = ht[torch.randint(len(ht), (min(len(ht), 4096),), device=DEV)]
            cand = g.cand[r]
            neg = cand[torch.randint(len(cand), (len(b), K), device=DEV)]
            if method == "joie":
                if r == TYPE:
                    f = torch.tanh(model.ct(model.e[b[:, 0]]))
                    pos = (f - model.c[b[:, 1]]).norm(dim=-1)
                    ng = (f.unsqueeze(1) - model.c[neg]).norm(dim=-1)
                else:
                    q = model.e[b[:, 0]] + model.r[g.rix[r]]
                    pos = (q - model.e[b[:, 1]]).norm(dim=-1)
                    ng = (q.unsqueeze(1) - model.e[neg]).norm(dim=-1)
                loss = loss + F.relu(1.0 + pos.unsqueeze(1) - ng).mean()
            else:
                pos = model.tri(H, b[:, 0], r, b[:, 1])
                ng = model.tri(H, b[:, 0], r, neg)
                loss = loss + F.binary_cross_entropy_with_logits(torch.cat([pos.unsqueeze(1), ng], 1),
                                                                 torch.cat([torch.ones_like(pos).unsqueeze(1), torch.zeros_like(ng)], 1))
        if method == "joie" and sub is not None:
            b = sub[torch.randint(len(sub), (min(len(sub), 4096),), device=DEV)]
            gc = torch.tanh(model.ha(model.c[b[:, 0]]))
            neg = torch.randint(g.ncls, (len(b), K), device=DEV)
            loss = loss + F.relu(1.0 + (gc - model.c[b[:, 1]]).norm(dim=-1).unsqueeze(1) - (gc.unsqueeze(1) - model.c[neg]).norm(dim=-1)).mean()
        if method in ("rgcn", "compgcn"):
            loss = loss + 1e-2 * model.R.pow(2).mean()
        if method == "complex":
            loss = loss + 1e-4 * (model.emb.pow(2).mean() + model.Rv.pow(2).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0:
            model.eval()
            with torch.no_grad():
                H = None if method == "joie" else model()
                m = internal_mrr(H) if method in PER_NAME else val_metric(G, Q, true_t, allrel, pools, *scorers(H))
            print(f"  step {step} loss {float(loss.detach()):.4f} val MRR {m:.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
            if m > best:
                best, bad, best_state = m, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_step = step
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        H = None if method == "joie" else model()
    return scorers(H), {"best_step": best_step, "val_mrr": round(best, 4), "dim": dim, "lr": lr}, best


def node_feats(G, g, maxlen):
    enc = Enc(maxlen)
    texts = [G["classes"][x] if k == "c" else x if k == "l" else G["inds"][x]["desc"] for k, x in g.nodes]
    f = enc.encode(texts)
    del enc
    torch.cuda.empty_cache()
    return f


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True, choices=sorted(MODE))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    ds, meth = a.dataset, a.method
    key = f"{meth}_s{a.seed}"
    fn = os.path.join(OUT, ds, "results.json")
    R = json.load(open(fn)) if os.path.exists(fn) else {}
    if key in R and not a.redo:
        print("exists:", ds, key)
        return
    G = json.load(open(os.path.join(OUT, ds, "graph.json"), encoding="utf-8"))
    Q, true_t, allrel, pools = queries(G)
    t0 = time.time()
    info = {}
    if meth == "sbert":
        st, sr = text_scorers(G, pools, Enc(SEQ[ds]))
    elif meth in GEO:
        enc, steps, lam = train_bienc(G, ds, a.seed, Q, true_t, allrel, pools, meth)
        st, sr = text_scorers(G, pools, enc, *lam)
        info.update(steps=steps, lam=lam, geometry=GEO[meth][0], start=GEO[meth][1], dim=GEO[meth][2] or 384)
    else:
        feats = node_feats(G, Graph(G, a.seed, False), SEQ[ds]) if meth in ("sage", "gat") else None
        best = None
        for dim in (64, 128):       # small grid, chosen on validation (own held-back facts / validation individuals)
            for lr in (1e-2, 3e-3):
                out = train_graph(G, meth, a.seed, Q, true_t, allrel, pools, feats=feats, dim=dim, lr=lr)
                print(f"  grid dim {dim} lr {lr}: val {out[2]:.4f}", flush=True)
                if best is None or out[2] > best[2]:
                    best = out
        (st, sr), info, _ = best
    res = evaluate(G, Q, true_t, allrel, pools, st, sr, seen_only=meth in PER_NAME)
    res["info"] = {**info, "minutes": round((time.time() - t0) / 60, 1)}
    R = json.load(open(fn)) if os.path.exists(fn) else {}
    R[key] = {MODE[meth]: res}
    json.dump(R, open(fn, "w"))
    print(ds, key, json.dumps({k: (v if k == "info" else {x: v[x] for x in ("n", "MRR", "H10")}) for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
