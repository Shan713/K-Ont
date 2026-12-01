"""Experiment A, step 3: OnT's own ranking evaluation, extended to individuals.

Every query is ranked with the model's own subsumption score, filtered (other true answers removed), as in OnT's
Tables 2-3: MRR, Hits@1, Hits@10, mean rank.

  T1 type prediction      which class is the individual in?            candidates: all classes
  T2 relation prediction  r(a, ?)                                      candidates: everything r ever points to
  T3 type inference       a class the individual belongs to only through the hierarchy (never stated)
Settings
  seen    the individual was trained, these facts were held out (T1/T2) or never stated (T3)
  unseen  the individual never appeared in training (all its facts are queries)
  unseen_class (DBpedia)  unseen individuals of classes that had no training individuals at all

Text an individual is given: name (its label: all the Box2EL rewrite has) or desc (its description). Every model is
scored with both; the main table uses each model's native input (ont0 / ont: desc, their strongest input; bx: name;
kont: desc). Lambda (centripetal weight of OnT's score) is chosen per model and input on validation individuals;
for T2 each model also gets the better of OnT's two existential scorers on validation: rotation (distance to f_r(B))
or text ("r some B" encoded as a sentence, OnT's nf3 form).

    .venv/Scripts/python.exe expA/evaluate.py --dataset aifb
"""
import argparse
import collections
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "expA")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import SEQ, ONT0, ancestors  # noqa: E402

GRID = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
CAP = 3000


def queries(G):
    L, P, inds = G["classes"], G["parents"], G["inds"]
    rng = random.Random(0)
    stated = {i: set(v["types"]) for i, v in inds.items()}
    allrel = collections.defaultdict(set)
    for i, v in inds.items():
        for r, k, t in v["rels"]:
            allrel[(i, r)].add((k, t))
    for h in G["heldout"]:
        if h[1] == "type":
            stated[h[0]].add(h[2])
        else:
            allrel[(h[0], h[1])].add((h[2], h[3]))
    true_t = {i: s | {a for t in s for a in ancestors(P, t)} for i, s in stated.items()}
    pools = collections.defaultdict(set)
    for (i, r), ts in allrel.items():
        pools[r] |= ts
    n_direct = len({t for s in stated.values() for t in s})
    Q = collections.defaultdict(list)   # (task, setting) -> [(ind, role, kind, target)]
    for i, v in sorted(inds.items()):
        sp = v["split"]
        setting = "unseen_class" if v.get("unseen_class") else {"test": "unseen", "val": "val"}.get(sp)
        if setting:
            if n_direct >= 3:
                Q[("T1", setting)] += [(i, None, "c", t) for t in sorted(stated[i])]
            Q[("T2", setting)] += [(i, r, k, t) for (j, r), ts in allrel.items() if j == i for k, t in sorted(ts)]
            if setting == "unseen":
                Q[("T3", "unseen")] += [(i, None, "c", t) for t in sorted(true_t[i] - stated[i])]
        else:   # training individual: entailed-only classes of its training types
            ent = {a for t in v["types"] for a in ancestors(P, t)} - stated[i]
            Q[("T3", "seen")] += [(i, None, "c", t) for t in sorted(ent)]
    for h in G["heldout"]:
        if h[1] == "type":
            Q[("T1", "seen")].append((h[0], None, "c", h[2]))
        else:
            Q[("T2", "seen")].append((h[0], h[1], h[2], h[3]))
    for k in list(Q):
        Q[k] = sorted(Q[k], key=str)
        if len(Q[k]) > CAP:
            Q[k] = sorted(rng.sample(Q[k], CAP), key=str)
        if not Q[k]:
            del Q[k]
    return dict(Q), true_t, allrel, {r: sorted(ts) for r, ts in pools.items()}


class Model:
    def __init__(self, path):
        import torch
        sys.path.insert(0, os.path.join(HERE, "OnT"))
        from ont.model import OntologyTransformer
        self.m = OntologyTransformer.from_pretrained(path)
        self.m.hit_model.eval()
        self.ball = self.m.manifold
        self.c = float(self.ball.c)
        self.torch = torch

    def enc(self, texts):
        with self.torch.no_grad():
            return self.m.encode(list(texts), batch_size=128, convert_to_tensor=True, show_progress_bar=False).float()

    def rot(self, role, texts):
        return self.torch.tensor(self.m.encode_existence([role] * len(texts), list(texts), batch_size=128), device="cuda").float()

    def dist(self, X, Y):
        """pairwise Poincare distance (closed form, = geoopt ball.dist)"""
        torch, c = self.torch, self.c
        Y = Y.double()
        ny = (Y * Y).sum(1)
        out = []
        for s in range(0, len(X), 1024):
            x = X[s:s + 1024].double()
            nx = (x * x).sum(1)
            sq = (nx.unsqueeze(1) + ny.unsqueeze(0) - 2 * x @ Y.T).clamp_min(0)
            den = (1 - c * nx).clamp_min(1e-15).unsqueeze(1) * (1 - c * ny).clamp_min(1e-15).unsqueeze(0)
            out.append((torch.acosh((1 + 2 * c * sq / den).clamp_min(1.0)) / c ** 0.5).float())
        return torch.cat(out)

    def score(self, X, Y, lam):
        return -(self.dist(X, Y) + lam * (self.ball.dist0(Y).unsqueeze(0) - self.ball.dist0(X).unsqueeze(1)))


def ranks(S, true_idx, filt):
    """S: queries x candidates; filt[k]: candidate indices to drop (other true answers)"""
    out = []
    for k in range(S.shape[0]):
        s = S[k].clone()
        if filt[k]:
            s[list(filt[k])] = -float("inf")
        out.append(int((s > S[k, true_idx[k]]).sum().item()) + 1)
    return out


def summ(rk):
    import numpy as np
    r = np.asarray(rk, dtype=float)
    return {"n": len(r), "MRR": round(float((1 / r).mean()), 4), "H1": round(float((r == 1).mean()), 4),
            "H10": round(float((r <= 10).mean()), 4), "MR": round(float(r.mean()), 1)}


def eval_model(path, G, Q, true_t, allrel, pools):
    M = Model(path)
    L, inds = G["classes"], G["inds"]
    classes = sorted(L)
    cix = {c: k for k, c in enumerate(classes)}
    C = M.enc([L[c] for c in classes])
    need = sorted({q[0] for qs in Q.values() for q in qs} | {t for ts in pools.values() for k, t in ts if k == "i"})
    out = {}
    for mode in ("name", "desc"):
        X = M.enc([inds[i][mode] for i in need])
        xi = {i: k for k, i in enumerate(need)}
        ttext = lambda k, t: L[t] if k == "c" else t if k == "l" else inds[t][mode]

        def run_types(qs, lam):
            Xq = X[[xi[q[0]] for q in qs]]
            S = M.score(Xq, C, lam)
            return ranks(S, [cix[q[3]] for q in qs], [{cix[c] for c in true_t[q[0]] if c != q[3]} for q in qs])

        P = {}
        for r, ts in pools.items():
            texts = [ttext(k, t) for k, t in ts]
            P[r] = {"ix": {kt: j for j, kt in enumerate(ts)}, "rot": M.rot(r, texts), "text": M.enc([f"{r} some {x}" for x in texts])}

        def run_rels(qs, lam, scorer):
            rk = []
            by = collections.defaultdict(list)
            for n, q in enumerate(qs):
                by[q[1]].append(n)
            res = [0] * len(qs)
            for r, ns in by.items():
                p = P[r]
                Xq = X[[xi[qs[n][0]] for n in ns]]
                S = -M.dist(Xq, p["rot"]) if scorer == "rot" else M.score(Xq, p["text"], lam)
                tr = [p["ix"][(qs[n][2], qs[n][3])] for n in ns]
                fl = [{p["ix"][kt] for kt in allrel[(qs[n][0], r)] if kt != (qs[n][2], qs[n][3])} for n in ns]
                for n, x in zip(ns, ranks(S, tr, fl)):
                    res[n] = x
            return res
        mrr = lambda rk: sum(1 / x for x in rk) / max(len(rk), 1)
        if ("T1", "val") in Q:
            lam = max(GRID, key=lambda g: mrr(run_types(Q[("T1", "val")], g)))
        elif ("T2", "val") in Q:
            lam = max(GRID, key=lambda g: mrr(run_rels(Q[("T2", "val")], g, "text")))
        else:
            lam = 0.0
        scorer = "rot"
        if ("T2", "val") in Q:
            scorer = max(("rot", "text"), key=lambda s: mrr(run_rels(Q[("T2", "val")], lam, s)))
        res = {"lambda": lam, "t2_scorer": scorer}
        for (task, setting), qs in Q.items():
            if setting == "val":
                continue
            rk = run_rels(qs, lam, scorer) if task == "T2" else run_types(qs, lam)
            res[f"{task}|{setting}"] = {**summ(rk), "_rr": [round(1 / x, 5) for x in rk]}
        out[mode] = res
    del M
    import torch
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    os.environ["ONT_MAX_SEQ"] = str(SEQ[a.dataset])
    ds = a.dataset
    G = json.load(open(os.path.join(OUT, ds, "graph.json"), encoding="utf-8"))
    Q, true_t, allrel, pools = queries(G)
    print(ds, {f"{k[0]}|{k[1]}": len(v) for k, v in Q.items()}, {r: len(v) for r, v in pools.items()}, flush=True)
    fn = os.path.join(OUT, ds, "results.json")
    R = json.load(open(fn)) if os.path.exists(fn) else {}
    runs = os.path.join(OUT, ds, "runs")
    models = {"ont0": ONT0}
    models.update({k: os.path.join(runs, k, "final") for k in sorted(os.listdir(runs)) if os.path.exists(os.path.join(runs, k, "final"))})
    for k, p in models.items():
        if k in R and not a.redo:
            continue
        t0 = time.time()
        R[k] = eval_model(p, G, Q, true_t, allrel, pools)
        print(k, f"{(time.time() - t0) / 60:.1f} min", json.dumps({m: {x: (y if not isinstance(y, dict) else {z: y[z] for z in ("MRR", "H10")})
                                                                     for x, y in v.items()} for m, v in R[k].items()}), flush=True)
        json.dump(R, open(fn, "w"))


if __name__ == "__main__":
    main()
