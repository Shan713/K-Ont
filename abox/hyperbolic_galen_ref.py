"""Reference for Step 62: what does a well-trained hyperbolic space look like on a pure ontology?

OnT-MiniLM-L12-galen (the model K-Ont starts from) on the ontology it was trained on, GALEN (medical, 35,501 named
concepts). Same measures as hyperbolic_proof.py, so the K-Ont numbers can be read against it:
  order    share of named subclass axioms (child -> parent) with the child farther from the origin
  depth    Spearman of ontology depth (shortest path from a top concept) vs distance from the origin
  levels   median distance from the origin per depth
Map: a subtree of GALEN (5 large branches, every concept to depth 5, at most --points), drawn exactly like the K-Ont
map (radius = exact hyperbolic distance from the origin, angles fitted to the pairwise distances).

    .venv/Scripts/python.exe abox/hyperbolic_galen_ref.py --stage compute
    .venv-crystallm/Scripts/python.exe abox/hyperbolic_galen_ref.py --stage plot
"""
import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict, deque

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(HERE, "data", "ont_bench", "extracted", "GALEN_OnT")
OUT = os.path.join(HERE, "data", "hyperbolic_proof")


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def graph():
    names = set(json.load(open(os.path.join(G, "concept_names.json"), encoding="utf-8")).values())
    edges = set()
    for line in open(os.path.join(G, "train.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["child"] in names and r["parent"] in names and r["child"] != r["parent"]:
            edges.add((r["child"], r["parent"]))
    kids, pars = defaultdict(set), defaultdict(set)
    for ch, pa in edges:
        kids[pa].add(ch)
        pars[ch].add(pa)
    nodes = {x for e in edges for x in e}
    roots = [n for n in nodes if not pars[n]]
    depth = {}
    q = deque((r, 0) for r in roots)
    while q:
        n, d = q.popleft()
        if n in depth:
            continue
        depth[n] = d
        q.extend((k, d + 1) for k in kids[n])
    return sorted(edges), kids, roots, depth


def stage_compute(a):
    sys.path.insert(0, os.path.join(HERE, "OnT"))
    import torch
    from ont.hit import HierarchyTransformer
    edges, kids, roots, depth = graph()
    nodes = sorted(depth)
    m = HierarchyTransformer.from_pretrained("Hui97/OnT-MiniLM-L12-galen", device="cuda").eval()
    man = m.manifold
    c = float(man.c)
    with torch.no_grad():
        E = m.encode(nodes, batch_size=128, convert_to_tensor=True, show_progress_bar=False).float()
        d0 = man.dist0(E).cpu().numpy()
    ix = {n: i for i, n in enumerate(nodes)}
    farther = [d0[ix[ch]] > d0[ix[pa]] for ch, pa in edges]
    dep = np.array([depth[n] for n in nodes])
    levels = {int(k): round(float(np.median(d0[dep == k])), 2) for k in range(0, min(dep.max(), 10) + 1) if (dep == k).sum() >= 5}
    rep = {"model": "Hui97/OnT-MiniLM-L12-galen", "ontology": "GALEN", "curvature": c, "concepts_in_hierarchy": len(nodes),
           "subclass_axioms": len(edges), "child_farther_pct": round(100 * float(np.mean(farther)), 1),
           "spearman_depth_vs_d0": round(spearman(dep, d0), 3), "median_d0_by_depth": levels,
           "d0_range": [round(float(d0.min()), 2), round(float(d0.max()), 2)]}
    # subtree for the map: the 5 largest branches below the top, every concept to depth 5
    top = sorted({k for r in roots for k in kids[r]} or roots, key=lambda n: -len(kids[n]))

    def below(n, lim):
        seen, q = {n}, deque([(n, 0)])
        while q:
            x, d = q.popleft()
            for k in kids[x]:
                if k not in seen and d + 1 <= lim:
                    seen.add(k)
                    q.append((k, d + 1))
        return seen
    sizes = sorted(((len(below(n, 4)), n) for n in top[:60]), reverse=True)
    branches = [n for _, n in sizes[:5]]
    pick, br = [], {}
    rnd = random.Random(0)
    for b in branches:
        s = sorted(below(b, 4))
        rnd.shuffle(s)
        s = [b] + [x for x in s if x != b][: a.points // len(branches) - 1]
        for x in s:
            if x not in br:
                br[x] = b
                pick.append(x)
    pick += [r for r in roots if r not in br][:3]
    P = E[[ix[n] for n in pick]]
    with torch.no_grad():
        Dt = torch.cat([man.dist(P[i:i + 256].unsqueeze(1), P.unsqueeze(0)) for i in range(0, len(P), 256)])
        rho = man.dist0(P)
    sc_ = math.sqrt(c)
    T0 = man.logmap0(P)
    _, _, Vt = torch.linalg.svd(T0 / T0.norm(dim=1, keepdim=True), full_matrices=False)
    th0 = torch.atan2(T0 @ Vt[1], T0 @ Vt[0])
    iu = torch.triu_indices(len(P), len(P), 1, device="cuda")
    dt = Dt[iu[0], iu[1]].clamp_min(1e-3)
    ch, sh = torch.cosh(sc_ * rho), torch.sinh(sc_ * rho)

    def d2(th):
        cosd = ch[iu[0]] * ch[iu[1]] - sh[iu[0]] * sh[iu[1]] * torch.cos(th[iu[0]] - th[iu[1]])
        return torch.acosh(cosd.clamp_min(1 + 1e-7)) / sc_
    best = None
    for restart in range(4):
        th = (th0 if restart == 0 else torch.rand(len(P), device="cuda") * 2 * math.pi).clone().requires_grad_(True)
        opt = torch.optim.Adam([th], lr=0.05)
        for _ in range(1500):
            opt.zero_grad()
            loss = (((d2(th) - dt) / dt) ** 2).mean()
            loss.backward()
            opt.step()
        if best is None or loss.item() < best[0]:
            best = (loss.item(), th.detach())
    th = best[1]
    xy = (torch.tanh(sc_ * rho / 2).unsqueeze(1) * torch.stack([torch.cos(th), torch.sin(th)], 1)).cpu().numpy()
    rep["map"] = {"branches": branches, "points": len(pick), "sammon_stress": round(best[0], 4)}
    sp = set(pick)
    np.savez_compressed(os.path.join(OUT, "galen_map2d.npz"), xy=xy)
    json.dump({"names": pick, "branch": [br.get(n) for n in pick], "depth": [depth[n] for n in pick],
               "edges": [[ch, pa] for ch, pa in edges if ch in sp and pa in sp]},
              open(os.path.join(OUT, "galen_map_labels.json"), "w", encoding="utf-8"))
    json.dump(rep, open(os.path.join(OUT, "galen_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def stage_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rep = json.load(open(os.path.join(OUT, "galen_report.json")))
    lab = json.load(open(os.path.join(OUT, "galen_map_labels.json"), encoding="utf-8"))
    xy = np.load(os.path.join(OUT, "galen_map2d.npz"))["xy"]
    c = rep["curvature"]
    lo, hi = a.zoom
    r = np.linalg.norm(xy, axis=1, keepdims=True)
    d0 = 2 / np.sqrt(c) * np.arctanh(np.clip(r, 0, 1 - 1e-9))
    z = xy / np.maximum(r, 1e-12) * np.clip((d0 - lo) / (hi - lo), 0, 1)
    ix = {n: i for i, n in enumerate(lab["names"])}
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    bcol = {b: cols[i] for i, b in enumerate(rep["map"]["branches"])}
    fig, ax = plt.subplots(figsize=(6.6, 6.8))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1, color="#888"))
    step = 2 if hi - lo <= 10 else 4
    for d in range(int(lo) + step, int(hi), step):
        rr = (d - lo) / (hi - lo)
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.4, ls=":", color="#bbb"))
        ax.annotate(f"d = {d}", (0, -rr), fontsize=6, color="#999", ha="center", va="top")
    for ch, pa in lab["edges"]:
        p, q = z[ix[ch]], z[ix[pa]]
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#9aa0aa", lw=0.25, zorder=1, alpha=0.6)
    dep = np.array(lab["depth"])
    for b in rep["map"]["branches"]:
        i = [n for n, x in enumerate(lab["branch"]) if x == b]
        ax.scatter(z[i, 0], z[i, 1], s=4 + 10 / (1 + dep[i]), c=bcol[b], lw=0, zorder=2, label=f"branch: {b}")
    for b in rep["map"]["branches"]:
        p = z[ix[b]]
        ax.scatter(*p, s=50, marker="D", c=bcol[b], edgecolors="black", lw=0.8, zorder=4)
        ax.annotate(b, p, fontsize=7, xytext=(5, 3), textcoords="offset points", zorder=5, color="#1d2129")
    ax.scatter([0], [0], marker="+", c="k", s=30, zorder=6)
    ax.set_xlim(-1.03, 1.03), ax.set_ylim(-1.03, 1.03), ax.set_aspect("equal"), ax.axis("off")
    ax.set_title("Reference: OnT on its own ontology (GALEN, medical)", fontsize=10)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7, frameon=False, markerscale=2)
    fig.subplots_adjust(bottom=0.12, top=0.95)
    fig.savefig(os.path.join(OUT, "fig_galen_reference.png"), dpi=220)

    # depth profile: GALEN reference vs K-Ont battery ontology
    k = json.load(open(os.path.join(OUT, "report.json"), encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    lv = rep["median_d0_by_depth"]
    ax.plot([int(x) for x in lv], list(lv.values()), "o-", color="#1f77b4", label="OnT on GALEN (reference)")
    for t, col, name in (("base", "#9aa0aa", "OnT-galen on battery graph (before)"), ("kont", "#a4123f", "K-Ont on battery graph (after)")):
        dd = k[t]["depth"]
        y = [dd["class level 0"]["median"], dd["class level 1"]["median"], dd["class level 2"]["median"],
             dd["individuals: crystals"]["median"]]
        ax.plot([0, 1, 2, 3], y, "s-", color=col, label=name)
    ax.set_xlabel("ontology depth (battery graph: 0 root, 1 family, 2 leaf family, 3 individuals)", fontsize=8)
    ax.set_ylabel("distance from the origin", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Deeper concepts sit farther out: the signature of a good hyperbolic hierarchy", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_depth_reference.png"), dpi=220)
    print("wrote figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["compute", "plot"])
    ap.add_argument("--points", type=int, default=900)
    ap.add_argument("--zoom", type=float, nargs=2, default=[10.0, 20.0])
    a = ap.parse_args()
    {"compute": stage_compute, "plot": stage_plot}[a.stage](a)
