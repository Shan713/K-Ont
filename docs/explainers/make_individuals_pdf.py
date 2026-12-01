"""Explainer: how Box2EL and K-Ont represent individuals (with bumps, worked 2-D example, and K-Ont's encoding
of one real material). Figures by matplotlib, page printed from HTML by headless Chrome.

Real K-Ont numbers come from docs/explainers/kont_probe.json, written by docs/explainers/probe_kont.py
(release checkpoint data/runs/full_grow5000_v2/final, CPU, lambda = 0 = that run's best_lambda).
Box2EL facts: Jackermeier, Chen & Horrocks, "Dual Box Embeddings for the Description Logic EL++", WWW 2024
(arXiv 2301.11118), sections 3.1-3.2, 4.3. The 2-D numbers are a hand-made toy, not a trained model.

    .venv\\Scripts\\python docs\\explainers\\make_individuals_pdf.py
    -> docs/explainers/G025_Individuals_Box2EL_vs_KOnt.pdf
"""
import html
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
P = json.load(open(os.path.join(HERE, "kont_probe.json"), encoding="utf-8"))

# palette
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
BLUE, ORANGE, GREEN, RED, PURPLE, TEAL = "#2563EB", "#EA580C", "#16A34A", "#DC2626", "#7C3AED", "#0D9488"
plt.rcParams.update({"font.family": ["Segoe UI", "Segoe UI Symbol", "Cambria Math"],"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

# ---------------- toy Box2EL world (n = 2) ----------------
SUB = (0, 0, 4, 4)       # x0, y0, x1, y1
CRY = (6, 0, 10, 4)
HEAD = (1, 1, 4, 2)
TAIL = (7, 2, 9, 3)
E = {"mp-1": (1, 0), "mp-2": (3, 1), "cr-1": (7, 1), "cr-2": (8, 3)}
BUMP = {"cr-1": (0.5, 1.5), "cr-2": (0.5, 0.5), "mp-1": (0.5, 1.5), "mp-2": (0.5, -0.5)}
TRUE = [("mp-1", "cr-1"), ("mp-2", "cr-2")]
FALSE = [("mp-1", "cr-2"), ("mp-2", "cr-1")]


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def outside(p, box):
    """per-axis amount by which point p lies outside the box, and its length"""
    x0, y0, x1, y1 = box
    v = (max(x0 - p[0], 0, p[0] - x1), max(y0 - p[1], 0, p[1] - y1))
    return v, float(np.hypot(*v))


def rect(ax, box, color, label, alpha=0.10, ls="-", lw=2, txt_xy=None, fs=10):
    x0, y0, x1, y1 = box
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color, alpha=alpha, edgecolor="none"))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=color, lw=lw, ls=ls))
    if label:
        tx, ty = txt_xy or (x0 + 0.08, y1 - 0.08)
        ax.text(tx, ty, label, color=color, fontsize=fs, fontweight="bold", va="top")


def point(ax, p, name, color, dx=0.12, dy=0.12, fs=10, ms=8, marker="o"):
    ax.plot(*p, marker=marker, color=color, ms=ms, zorder=5, mec="white", mew=1.5)
    if name:
        ax.text(p[0] + dx, p[1] + dy, name, color=color, fontsize=fs, fontweight="bold", zorder=6)


def arrow(ax, a, b, color, lw=2, ls="-", ms=14):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, zorder=4))


def base_axes(ax, xlim=(-0.6, 10.6), ylim=(-0.9, 5.0)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_world():
    fig, ax = plt.subplots(figsize=(10, 5.0))
    base_axes(ax)
    rect(ax, SUB, BLUE, "Substance  (class box)\nl = (0,0), u = (4,4)", alpha=0.07)
    rect(ax, CRY, ORANGE, "Crystal  (class box)\nl = (6,0), u = (10,4)", alpha=0.07)
    rect(ax, HEAD, PURPLE, "Head(hasStructure)", alpha=0.16, ls="--", txt_xy=(1.1, 1.92), fs=9)
    rect(ax, TAIL, TEAL, "Tail(hasStructure)", alpha=0.16, ls="--", txt_xy=(7.1, 2.92), fs=9)
    for k, p in E.items():
        off = {"mp-1": (0.12, -0.38), "mp-2": (0.12, -0.38), "cr-1": (0.12, -0.38), "cr-2": (0.15, 0.15)}[k]
        point(ax, p, f"{k}  e={p}", BLUE if k.startswith("mp") else ORANGE, dx=off[0], dy=off[1])
    ax.set_title("Figure 1.  The whole Box2EL model for 4 individuals, 2 classes, 1 role (n = 2 dimensions)",
                 loc="left", fontsize=11, color=INK)
    ax.text(-0.5, -0.75, "Points = individuals (zero-size boxes).  Solid boxes = classes.  Dashed boxes = the role's "
            "Head and Tail boxes.  Bumps are not drawn here (Figure 2).", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f1_world.png"), dpi=170)
    plt.close(fig)


def fig_bumps():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.2, 2.2)
    ax.axis("off")
    for i, (k, b) in enumerate(BUMP.items()):
        x0 = 0.6 + i * 2.45
        ax.add_patch(Circle((x0, 0), 0.05, color=INK))
        arrow(ax, (x0, 0), (x0 + b[0], b[1]), BLUE if k.startswith("mp") else ORANGE, lw=2.5)
        ax.text(x0 - 0.1, -0.75, f"Bump({k}) = {b}", fontsize=10, color=INK, fontweight="bold")
        ax.plot([x0 - 0.3, x0 + 1.2], [0, 0], color=GRID, lw=0.8)
        ax.plot([x0, x0], [-0.5, 1.8], color=GRID, lw=0.8)
    ax.set_title("Figure 2.  Every individual also owns a bump: a learned arrow (n numbers) that it lends to its partner",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f2_bumps.png"), dpi=170)
    plt.close(fig)


def fig_checks():
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.2))
    for col, (pairs, kind) in enumerate([(TRUE, "TRUE pairs"), (FALSE, "FALSE pairs")]):
        for row, side in enumerate(("HEAD", "TAIL")):
            ax = axs[row, col]
            if side == "HEAD":
                base_axes(ax, (-0.4, 4.8), (-0.6, 3.2))
                rect(ax, SUB, BLUE, "", alpha=0.04, lw=1)
                rect(ax, HEAD, PURPLE, "Head box", alpha=0.16, ls="--", txt_xy=(1.05, 1.95), fs=9)
            else:
                base_axes(ax, (5.6, 10.4), (-0.6, 5.0))
                rect(ax, CRY, ORANGE, "", alpha=0.04, lw=1)
                rect(ax, TAIL, TEAL, "Tail box", alpha=0.16, ls="--", txt_xy=(7.05, 2.95), fs=9)
            lines = []
            for i, (a, b) in enumerate(pairs, 1):
                if side == "HEAD":
                    me, partner, box, col_pt = a, b, HEAD, BLUE
                else:
                    me, partner, box, col_pt = b, a, TAIL, ORANGE
                p = E[me]
                q = add(p, BUMP[partner])
                _, dist = outside(q, box)
                ok = dist == 0
                c = GREEN if ok else RED
                point(ax, p, me, col_pt, dx=0.1, dy=-0.32, fs=9)
                arrow(ax, p, q, c)
                point(ax, q, "", c, ms=10, marker="X")
                ax.text(q[0] + 0.12, q[1] + 0.08, f"({i})", fontsize=9, color=c, fontweight="bold")
                if not ok:
                    edge_y = box[1] if q[1] < box[1] else box[3]
                    ax.plot([q[0], q[0]], [q[1], edge_y], color=RED, lw=1.8, ls=":")
                lines.append((f"({i})  e({me}) + Bump({partner}) = {p} + {BUMP[partner]} = {q}   ->   "
                              + ("inside, distance 0" if ok else f"outside by {dist:.1f}"), c))
            for j, (t, c) in enumerate(lines):
                ax.text(0.0, -0.14 - 0.075 * j, t, transform=ax.transAxes, fontsize=8.6, color=c, fontweight="bold")
            ax.set_title(f"{side} check, {kind}", fontsize=10.5, color=GREEN if col == 0 else RED, loc="left")
    fig.suptitle("Figure 3.  hasStructure(a, b) is accepted only if BOTH bumped points land inside the role's boxes",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(h_pad=3.5)
    fig.savefig(os.path.join(FIG, "f3_checks.png"), dpi=170)
    plt.close(fig)


def violation(a, b):
    return outside(add(E[a], BUMP[b]), HEAD)[1] + outside(add(E[b], BUMP[a]), TAIL)[1]


def fig_rank():
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.7))
    for ax, a in zip(axs, ["mp-1", "mp-2"]):
        cands = ["cr-1", "cr-2"]
        vals = [violation(a, b) for b in cands]
        cols = [GREEN if (a, b) in TRUE else RED for b in cands]
        ax.barh(cands, [-v if v else -0.03 for v in vals], color=cols, height=0.5)
        for i, v in enumerate(vals):
            ax.text(-v - 0.08 if v else -0.12, i, f"score = -{v:.1f}" if v else "score = 0 (best)", va="center",
                    ha="right", fontsize=9, color=INK)
        ax.set_xlim(-3.4, 0.3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(f"Query: hasStructure({a}, ?)", fontsize=10, loc="left")
        ax.set_xlabel("score = -(head outside-distance + tail outside-distance)")
    fig.suptitle("Figure 4.  Link prediction = rank every candidate by how far its two checks are from passing",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f4_rank.png"), dpi=170)
    plt.close(fig)


def fig_train():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    # positive: a true pair starts outside, gradient pulls it in
    ax = axs[0]
    base_axes(ax, (0.4, 4.4), (-0.4, 2.6))
    rect(ax, HEAD, PURPLE, "Head box (moves too)", alpha=0.14, ls="--", txt_xy=(1.05, 2.45), fs=9)
    ax.add_patch(Rectangle((1, 0.85), 3, 1.15, facecolor="none", edgecolor=PURPLE, lw=1.2, ls=":"))
    p = (1, 0.0)
    q0 = (1.5, 0.7)
    point(ax, p, "e(mp-1)", BLUE, dx=0.1, dy=-0.3, fs=9)
    arrow(ax, p, q0, RED, ls="--")
    point(ax, q0, "", RED, marker="X")
    ax.text(1.62, 0.55, "start: bumped point 0.3 below the box\nloss = 0.3", fontsize=8.5, color=RED)
    arrow(ax, (1.5, 0.75), (1.5, 1.25), GREEN, lw=2.5)
    point(ax, (1.5, 1.3), "", GREEN, marker="X")
    ax.text(1.62, 1.33, "after training: inside, loss = 0", fontsize=8.5, color=GREEN)
    ax.text(2.4, 0.05, "gradient moves 3 things:\n  e(mp-1)  up,  Bump(cr-1)  up,\n  Head box's lower edge  down",
            fontsize=8.5, color=INK)
    ax.set_title("Positive axiom: pull the bumped point INTO the box", fontsize=10.5, loc="left", color=GREEN)
    # negative
    ax = axs[1]
    base_axes(ax, (0.4, 4.4), (-0.4, 2.6))
    rect(ax, HEAD, PURPLE, "Head box", alpha=0.14, ls="--", txt_xy=(1.05, 2.45), fs=9)
    ax.axhspan(1 - 0.6, 1, xmin=0.15, xmax=0.9, color=RED, alpha=0.08)
    q = (2.3, 0.85)
    point(ax, q, "", RED, marker="X")
    ax.text(2.42, 0.78, "random wrong partner b'  : only 0.15 outside", fontsize=8.5, color=RED)
    arrow(ax, (2.3, 0.8), (2.3, 0.3), RED, lw=2.5)
    point(ax, (2.3, 0.25), "", GREEN, marker="X")
    ax.text(2.42, 0.1, "pushed until at least delta outside", fontsize=8.5, color=GREEN)
    ax.text(0.5, 0.48, "delta zone", fontsize=8, color=RED, rotation=90)
    ax.set_title("Negative sample: push a corrupted pair OUT by a margin", fontsize=10.5, loc="left", color=RED)
    fig.suptitle("Figure 5.  How training sets the points, bumps and boxes (schematic; numbers illustrative)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f5_train.png"), dpi=170)
    plt.close(fig)


def fig_without_bumps():
    fig, ax = plt.subplots(figsize=(10, 3.4))
    base_axes(ax, (-0.4, 10.4), (-0.6, 4.4))
    rect(ax, (0.5, 0, 3.5, 1.5), PURPLE, "Head box", alpha=0.16, ls="--", txt_xy=(0.55, 1.95), fs=9)
    rect(ax, (6.5, 0.5, 9.5, 3.5), TEAL, "Tail box", alpha=0.16, ls="--", txt_xy=(6.55, 3.95), fs=9)
    for k, p in {"mp-1": (1, 0.5), "mp-2": (3, 1)}.items():
        point(ax, p, k, BLUE, fs=9)
    for k, p in {"cr-1": (7, 1), "cr-2": (8.5, 3)}.items():
        point(ax, p, k, ORANGE, fs=9)
    for a, pa in {"mp-1": (1, 0.5), "mp-2": (3, 1)}.items():
        for b, pb in {"cr-1": (7, 1), "cr-2": (8.5, 3)}.items():
            good = (a, b) in TRUE
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=GREEN if good else RED, lw=1.3, ls="-" if good else "--",
                    alpha=0.8)
    ax.text(4.0, 3.7, "Rule without bumps:  e(a) in Head  AND  e(b) in Tail", fontsize=10, color=INK,
            fontweight="bold")
    ax.text(4.0, 3.2, "all 4 pairs pass  ->  the 2 false links (red dashed) are accepted too", fontsize=9.5,
            color=RED)
    ax.set_title("Figure 6.  Why bumps exist: without them a role box cannot say WHICH pairs are linked",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f6_nobump.png"), dpi=170)
    plt.close(fig)


# ---------------- K-Ont figures (real numbers) ----------------
SQC = (1 / 384) ** 0.5


def r_of(d0):
    """hyperbolic distance from centre -> Euclidean radius as a fraction of the ball radius"""
    return np.tanh(SQC * d0 / 2)


def fig_radial():
    fig, ax = plt.subplots(figsize=(10, 2.9))
    ax.set_xlim(10.5, 20.2)
    ax.set_ylim(-1.3, 1.9)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    cls = P["classes"]
    items = [(c, v["d0"], ORANGE) for c, v in cls.items()]
    items += [("LiFePO4 (mp-19017)", P["x_d0"], BLUE), ("LiMnPO4 (never in KG)", P["new_LiMnPO4"]["d0"], GREEN)]
    items.sort(key=lambda t: t[1])
    tiers = [0.55, -0.75, 1.15]
    for i, (n, d, c) in enumerate(items):
        y = -0.75 if "LiFePO4" in n else (1.15 if "LiMnPO4" in n else tiers[i % 3])
        ax.plot([d, d], [0, y * 0.75], color=c, lw=1)
        ax.plot(d, 0, "o", color=c, ms=9, mec="white", mew=1.5)
        ax.text(d, y, f"{n}\n{d:.2f}", ha="center", fontsize=8.4, color=c, fontweight="bold")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("hyperbolic distance from the centre of the ball, d0  (centre = most general)")
    ax.set_title("Figure 9.  Real K-Ont points: every class sits nearer the centre than the materials under it",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f9_radial.png"), dpi=170)
    plt.close(fig)


def fig_scores():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    cls = sorted(P["classes"].items(), key=lambda t: t[1]["dist_to_LFP"])
    names = [c for c, _ in cls][::-1]
    vals = [v["dist_to_LFP"] for _, v in cls][::-1]
    ax.barh(names, vals, color=[GREEN if n == "substance" else GRID for n in names], height=0.6,
            edgecolor=[GREEN if n == "substance" else MUTED for n in names])
    for i, v in enumerate(vals):
        ax.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlim(0, 31)
    ax.set_xlabel("hyperbolic distance  d(LiFePO4, class)")
    ax.set_title("Type: which class is LiFePO4 under?", fontsize=10.5, loc="left")
    ax = axs[1]
    hs = sorted(P["hasStructure"], key=lambda t: t["score"])
    lab = [f"{h['formula']}  {h['sg'].replace('Space group: ', '')}" for h in hs]
    sc = [h["score"] for h in hs]
    own = [h["crystal_of"] == "mp-19017" for h in hs]
    ax.barh(lab, [-s for s in sc], color=[GREEN if o else GRID for o in own],
            edgecolor=[GREEN if o else MUTED for o in own], height=0.6)
    for i, s in enumerate(sc):
        ax.text(-s + 0.1, i, f"{-s:.2f}", va="center", fontsize=8.5)
    ax.set_xlim(20, 26.5)
    ax.set_xlabel("distance to \"has structure some <crystal text>\"   (lower = better)")
    ax.set_title("Relation: which Fe-Li-P-O crystal is LiFePO4's?", fontsize=10.5, loc="left")
    fig.suptitle("Figure 10.  Real scores from the release model (lambda = 0, so score = -distance). Green = correct",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f10_scores.png"), dpi=170)
    plt.close(fig)


def fig_pool():
    fig, ax = plt.subplots(figsize=(10, 3.0))
    rng = np.random.default_rng(3)
    T = 24
    M = rng.normal(0, 1, (T, 48))
    ax.imshow(M, aspect="auto", cmap="RdBu", extent=(0, 4.8, 0, 2.4), vmin=-2.5, vmax=2.5)
    ax.text(0, 2.55, "207 token vectors x 384 numbers (after 12 attention layers)", fontsize=9, color=INK)
    ax.annotate("", xy=(6.0, 1.2), xytext=(5.0, 1.2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
    ax.text(5.05, 1.35, "average\neach column", fontsize=8.5, color=INK)
    v = M.mean(0)[None, :]
    ax.imshow(v, aspect="auto", cmap="RdBu", extent=(6.2, 11.0, 1.05, 1.35), vmin=-1, vmax=1)
    xs = P["x_first8"]
    ax.text(6.2, 1.55, "one vector x of 384 numbers = the material's point", fontsize=9, color=INK)
    ax.text(6.2, 0.55, "x = (" + ", ".join(f"{t:.2f}" for t in xs) + ", ... )   real first 8 values for LiFePO4",
            fontsize=8.5, color=BLUE)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    ax.set_title("Figure 8.  Mean pooling: many token vectors become one point (colours illustrative, values real)",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f8_pool.png"), dpi=170)
    plt.close(fig)


def fig_losses():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax in axs:
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.5, 1.08)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Circle((0, 0), 1, facecolor="#F8FAFC", edgecolor=MUTED, lw=1.2))
        ax.plot(0, 0, "+", color=MUTED, ms=10)
        ax.text(0.03, -0.1, "centre", fontsize=8, color=MUTED)
    ax = axs[0]
    par, chi, neg = (0.35, 0.25), (0.62, 0.42), (-0.45, 0.45)
    point(ax, par, '"substance"', ORANGE, dx=-0.32, dy=-0.13, fs=9)
    point(ax, chi, "V(LiFePO4)", BLUE, dx=0.04, dy=0.05, fs=9)
    point(ax, neg, '"crystal structure"\n(negative)', RED, dx=-0.35, dy=0.06, fs=9)
    ax.plot(*zip(chi, par), color=GREEN, lw=2)
    ax.plot(*zip(chi, neg), color=RED, lw=1.5, ls="--")
    ax.text(-1.05, -1.4, "contrastive:  max(0,  d(child, parent) - d(child, negative) + 3.0)\n"
            "child must be nearer its parent than the negative, by 3", fontsize=8.6, color=INK)
    ax.set_title("Type row: V(LiFePO4) ⊑ \"substance\"", fontsize=10.5, loc="left")
    ax = axs[1]
    point(ax, par, '"substance"', ORANGE, dx=-0.32, dy=-0.13, fs=9)
    point(ax, chi, "V(LiFePO4)", BLUE, dx=0.04, dy=0.05, fs=9)
    ax.add_patch(Circle((0, 0), np.hypot(*par), fill=False, ls=":", color=ORANGE))
    ax.add_patch(Circle((0, 0), np.hypot(*chi), fill=False, ls=":", color=BLUE))
    ax.text(-1.05, -1.4, "centripetal:  max(0,  ||parent|| - ||child|| + 0.5)\n"
            "parent must be nearer the centre than the child, by 0.5", fontsize=8.6, color=INK)
    ax.set_title("Same row, second loss: individuals become leaves", fontsize=10.5, loc="left")
    fig.suptitle("Figure 11.  OnT's two hierarchy losses, applied to an individual (schematic)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f11_losses.png"), dpi=170)
    plt.close(fig)


def fig_new():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    nn = [n for n in P["nn"] if n["d"] > 0][:5]
    names = ["LiMnPO4 (new, never in KG)"] + [f"{n['formula']} ({n['id']})" for n in nn]
    vals = [P["new_LiMnPO4"]["d_to_LFP"]] + [n["d"] for n in nn]
    ax.barh(names[::-1], vals[::-1], color=[GREEN] + [GRID] * 5 if False else [GRID] * 5 + [GREEN],
            edgecolor=[MUTED] * 5 + [GREEN], height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.15, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 18)
    ax.set_xlabel("hyperbolic distance to LiFePO4")
    ax.set_title("Figure 12.  A material the model never saw lands right next to its analogue (one encoding pass)",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f12_new.png"), dpi=170)
    plt.close(fig)


# ---------------- HTML ----------------
CSS = """
@page { size: A4; margin: 13mm 14mm 13mm 14mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; color: #1F2937; font-size: 10pt; line-height: 1.42; }
h1 { font-size: 19pt; margin: 0 0 2px 0; color: #111827; }
h2 { font-size: 14pt; margin: 18px 0 6px 0; color: #1E3A8A; border-bottom: 2px solid #DBEAFE; padding-bottom: 3px; }
h3 { font-size: 11.5pt; margin: 12px 0 4px 0; color: #111827; }
.sub { color: #6B7280; font-size: 9.5pt; margin-bottom: 10px; }
img { width: 100%; margin: 6px 0 4px 0; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px 0; font-size: 9.2pt; }
th { background: #EFF6FF; color: #1E3A8A; text-align: left; padding: 5px 6px; border: 1px solid #DBEAFE; }
td { padding: 4px 6px; border: 1px solid #E5E7EB; vertical-align: top; }
.box { border-radius: 8px; padding: 8px 11px; margin: 8px 0; }
.key { background: #F0FDF4; border: 1px solid #BBF7D0; }
.warn { background: #FEF2F2; border: 1px solid #FECACA; }
.note { background: #F8FAFC; border: 1px solid #E2E8F0; }
.eq { font-family: Consolas, monospace; background: #F1F5F9; padding: 6px 9px; border-radius: 6px; margin: 6px 0;
      font-size: 9.6pt; white-space: pre-wrap; }
code { font-family: Consolas, monospace; background: #F1F5F9; padding: 0 3px; border-radius: 3px; font-size: 9.2pt; }
.pipe { display: flex; align-items: stretch; gap: 0; margin: 8px 0; }
.st { flex: 1; border: 1.5px solid #93C5FD; background: #EFF6FF; border-radius: 8px; padding: 6px 7px; font-size: 8.6pt; }
.st b { display: block; color: #1E3A8A; font-size: 9pt; margin-bottom: 2px; }
.ar { align-self: center; color: #1E3A8A; font-size: 15pt; padding: 0 3px; }
.tok { display: inline-block; border: 1px solid #C7D2FE; background: #EEF2FF; border-radius: 4px; padding: 0 4px;
       margin: 1.5px; font-family: Consolas, monospace; font-size: 8.4pt; }
.tok.hl { background: #FEF3C7; border-color: #FCD34D; }
.sent { font-family: Consolas, monospace; font-size: 8.4pt; background: #F8FAFC; border: 1px solid #E2E8F0;
        border-radius: 6px; padding: 6px 9px; white-space: pre-wrap; line-height: 1.3; }
.two { display: flex; gap: 12px; }
.two > div { flex: 1; }
.pb { page-break-before: always; }
.mat { font-family: Consolas, monospace; font-size: 8.4pt; border-collapse: collapse; width: auto; }
.mat td { border: 1px solid #CBD5E1; padding: 2px 6px; }
"""


def img(name):
    return f"<img src='fig/{name}'>"


def e(s):
    return html.escape(str(s))


def build():
    c = P["classes"]
    nl = P["new_LiMnPO4"]
    toks = P["tokens_first"]
    hl = {"life", "##po", "##4"}
    tok_html = "".join(f"<span class='tok{' hl' if t in hl else ''}'>{e(t)}</span>" for t in toks)
    tok_html += " <span style='color:#6B7280'>... </span>" + "".join(
        f"<span class='tok'>{e(t)}</span>" for t in P["tokens_last"])
    hs = sorted(P["hasStructure"], key=lambda t: -t["score"])
    own = [h for h in hs if h["crystal_of"] == "mp-19017"][0]
    best_other = max(h["score"] for h in hs if h["crystal_of"] != "mp-19017")
    nn_other = [n for n in P["nn"] if n["d"] > 0][0]

    o = [f"<!doctype html><html><head><meta charset='utf-8'><title>Individuals: Box2EL vs K-Ont</title>"
         f"<style>{CSS}</style></head><body>"]
    o.append("<h1>How individuals are represented: Box2EL vs K-Ont</h1>")
    o.append("<div class='sub'>G025 K-Ont &middot; explainer for the guide &middot; Box2EL = Jackermeier, Chen &amp; "
             "Horrocks, <i>Dual Box Embeddings for the Description Logic EL++</i>, WWW 2024 (arXiv 2301.11118) "
             "&middot; OnT = Yang et al., <i>Language Models as Ontology Encoders</i>, ISWC 2025 (arXiv 2507.14334)</div>")

    o.append("<div class='box key'><b>The short answer.</b> OnT's paper (§3.1) says ABox facts \"can be transformed "
             "into equivalent TBox axioms by treating instances as classes\" and cites Box2EL for it. Box2EL does this "
             "with <b>nominals</b>: a fact about an individual becomes an axiom about the one-member class "
             "<code>{a}</code>. K-Ont uses <b>the same two rewrite rules</b>, but where Box2EL gives <code>{a}</code> a "
             "<b>learned point stored per ID</b>, K-Ont <b>computes the point by reading a text description of the "
             "individual</b> with the language model. Same logic, different representation. That difference is why "
             "K-Ont can place individuals it has never seen.</div>")

    o.append("<table><tr><th>Fact in the graph</th><th>Box2EL axiom</th><th>K-Ont training row</th></tr>"
             "<tr><td>mp-19017 is a Substance &nbsp;<code>C(a)</code></td><td><code>{mp-19017} ⊑ Substance</code></td>"
             "<td><code>V(mp-19017) ⊑ \"substance\"</code></td></tr>"
             "<tr><td>mp-19017 hasStructure its crystal &nbsp;<code>r(a,b)</code></td>"
             "<td><code>{mp-19017} ⊑ ∃hasStructure.{cr-19017}</code></td>"
             "<td><code>V(mp-19017) ⊑ ∃hasStructure.V(cr-19017)</code></td></tr>"
             "<tr><td>band gap 3.92 eV, formula, stable, lattice, sites ...</td><td>no axiom (numbers are not "
             "individuals)</td><td>written into the text <code>V(mp-19017)</code></td></tr></table>")

    # ---------- Part A ----------
    o.append("<h2>Part A. Box2EL in detail</h2>")
    o.append("<h3>A1. What Box2EL stores</h3>")
    o.append("<p>Pick a dimension <b>n</b> (a setting, tuned per dataset; OnT's paper re-ran Box2EL with n = 200; "
             "the figures here use n = 2 so they can be drawn). Then every item gets its own learnable numbers, "
             "random at the start and moved by gradient descent:</p>")
    o.append("<table><tr><th>Item</th><th>Geometry</th><th>Numbers stored</th><th>2-D toy</th></tr>"
             "<tr><td>class C</td><td>box: lower corner l<sub>C</sub>, upper corner u<sub>C</sub></td><td>2n</td>"
             "<td>Substance l=(0,0) u=(4,4)</td></tr>"
             "<tr><td>individual a</td><td>point e<sub>a</sub> (= a box with l = u: zero size, one member)</td>"
             "<td>n</td><td>mp-1 e=(1,0)</td></tr>"
             "<tr><td>class or individual</td><td>bump vector Bump(&middot;): an arrow</td><td>n</td>"
             "<td>Bump(cr-1)=(0.5,1.5)</td></tr>"
             "<tr><td>role r</td><td>two boxes: Head(r), Tail(r)</td><td>4n</td><td>Head=[1,4]&times;[1,2]</td></tr>"
             "</table>")
    o.append("<div class='two'><div><p><b>\"One row per individual\"</b> means all individual points sit in one "
             "matrix, one row per ID. The model never reads a name or a property: an individual <i>is</i> its row "
             "number.</p><table class='mat'><tr><td>row 0</td><td>mp-1</td><td>( 1.0, 0.0 )</td></tr>"
             "<tr><td>row 1</td><td>mp-2</td><td>( 3.0, 1.0 )</td></tr><tr><td>row 2</td><td>cr-1</td>"
             "<td>( 7.0, 1.0 )</td></tr><tr><td>row 3</td><td>cr-2</td><td>( 8.0, 3.0 )</td></tr>"
             "<tr><td>row 4</td><td>mp-3 (new)</td><td style='color:#DC2626'>does not exist</td></tr></table></div>"
             "<div><p><b>Cost at our scale</b> (about 10,000 materials + crystals, n = 200):</p>"
             "<p>points 10,000 &times; 200 = 2.0 M numbers<br>bumps 10,000 &times; 200 = 2.0 M numbers<br>"
             "<b>&asymp; 4 M numbers, each tied to one specific ID.</b> 100,000 more materials = 40 M more.</p>"
             "<p>Toy model: 36 numbers in total, of which 24 belong to individuals.</p></div></div>")
    o.append(img("f1_world.png"))

    o.append("<h3>A2. Class membership with many individuals</h3>")
    o.append("<p><code>{a} ⊑ C</code> is satisfied when a's point is inside C's box. The inclusion loss is the "
             "length of the amount by which the point sticks out of the box (per axis, then the norm); it is zero "
             "once the point is inside (Box2EL adds a small margin &gamma;):</p>")
    o.append("<div class='eq'>loss({a} ⊑ C) = || max(0,  |e_a − centre_C| − halfwidth_C + γ) ||        "
             "(per axis, then length)</div>")
    o.append("<ul><li><b>Many individuals in one class:</b> all their points must be inside the same box, so the box "
             "stretches to cover them.</li><li><b>One individual in two classes:</b> its point must be in the "
             "overlap of the two boxes (two boxes always overlap in a box; this is why OnT calls box methods "
             "\"closed under intersection\").</li><li><b>Nothing here pushes two individuals apart.</b> mp-1 and mp-2 "
             "could sit on the same spot unless other axioms or negative samples separate them.</li></ul>")

    o.append("<h3>A3. Bumps: what they are</h3>")
    o.append("<p>The bump idea comes from BoxE (Abboud et al., NeurIPS 2020, link prediction) and Box2EL reuses it. "
             "A bump is <b>one more learned vector per class or individual, n numbers, living in the same space as "
             "the points</b>. It is an arrow, not a location. There is no separate \"bump space\" with its own "
             "geometry: what people loosely call the bump space is the set of <b>bumped positions</b>, a point moved "
             "by its partner's arrow, <code>e<sub>a</sub> + Bump(b)</code>. Those bumped positions are what get tested "
             "against the role's boxes.</p>")
    o.append(img("f2_bumps.png"))
    o.append("<p><b>How a bump is calculated:</b> it is not computed from any feature or formula. It starts random "
             "and is learned by gradient descent, exactly like the points: every role axiom that involves b sends a "
             "gradient into Bump(b). Box2EL also adds a small regulariser on the size of every bump "
             "(&Sigma; ||Bump(C)|| over classes and individuals) so bumps do not grow without limit.</p>")

    o.append("<h3 class='pb'>A4. Why bumps are needed</h3>")
    o.append(img("f6_nobump.png"))
    o.append("<p>A role is one Head box and one Tail box shared by <i>every</i> pair. If the rule were only "
             "\"subject inside Head, object inside Tail\", then once every material is in Head and every crystal in "
             "Tail, <b>every</b> material would be linked to <b>every</b> crystal. The bump makes the test "
             "<b>pair-specific</b>: the subject is shifted by <i>its partner's</i> arrow before it is tested.</p>")
    o.append("<div class='eq'>r(a, b) holds   ⇔   e_a + Bump(b) ∈ Head(r)    AND    e_b + Bump(a) ∈ Tail(r)\n"
             "(for classes: Box(C) + Bump(D) ⊆ Head(r) and Box(D) + Bump(C) ⊆ Tail(r), i.e. C ⊑ ∃r.D)</div>")

    o.append("<h3>A5. Worked check: how one link is accepted and another rejected</h3>")
    o.append(img("f3_checks.png"))
    rows = []
    for a, b in TRUE + FALSE:
        hq = add(E[a], BUMP[b]); tq = add(E[b], BUMP[a])
        hv = outside(hq, HEAD)[1]; tv = outside(tq, TAIL)[1]
        ok = hv == 0 and tv == 0
        rows.append(f"<tr><td><b>{a} &rarr; {b}</b> ({'true' if (a, b) in TRUE else 'false'})</td>"
                    f"<td>{E[a]} + {BUMP[b]} = <b>{hq}</b> &rarr; {'inside' if hv == 0 else f'outside by {hv:.1f}'}</td>"
                    f"<td>{E[b]} + {BUMP[a]} = <b>{tq}</b> &rarr; {'inside' if tv == 0 else f'outside by {tv:.1f}'}</td>"
                    f"<td style='color:{'#16A34A' if ok else '#DC2626'}'><b>{'LINKED' if ok else 'NOT LINKED'}</b>"
                    f"<br>total outside {hv + tv:.1f}</td></tr>")
    o.append("<table><tr><th>Pair</th><th>Head check: e(a) + Bump(b), box [1,4]&times;[1,2]</th>"
             "<th>Tail check: e(b) + Bump(a), box [7,9]&times;[2,3]</th><th>Verdict</th></tr>" + "".join(rows) + "</table>")
    o.append("<div class='box warn'><b>How \"not linked\" is concluded, step by step</b> (mp-1 &rarr; cr-2):<br>"
             "1. Shift mp-1 by cr-2's arrow: (1,0) + (0.5,0.5) = (1.5, 0.5).<br>"
             "2. Compare with Head = x&isin;[1,4], y&isin;[1,2]: x = 1.5 is fine, y = 0.5 is 0.5 below the bottom edge "
             "&rarr; outside by 0.5.<br>"
             "3. Shift cr-2 by mp-1's arrow: (8,3) + (0.5,1.5) = (8.5, 4.5). Tail = x&isin;[7,9], y&isin;[2,3]: "
             "y is 1.5 above the top &rarr; outside by 1.5.<br>"
             "4. A link holds only if <b>both</b> distances are 0. Here they are 0.5 and 1.5, so the model does not "
             "entail the link. In evaluation there is no hard yes/no: every candidate gets a score from these "
             "distances and the candidates are ranked (Figure 4). The false pair simply ranks below the true one.</div>")
    o.append(img("f4_rank.png"))
    o.append("<p class='sub'>The ranking score drawn here (minus the sum of the two outside-distances) is the "
             "illustration used throughout this note. Box2EL's exact ranking formula is in its Appendix F, which "
             "should be quoted from the paper itself before it is cited.</p>")

    o.append("<h3>A6. How training gets the numbers there</h3>")
    o.append(img("f5_train.png"))
    o.append("<ul><li><b>Positive axioms</b> (true facts): loss = how far the bumped points are outside the boxes. "
             "The gradient moves the point e<sub>a</sub>, the partner's bump, and the box edges, all at once.</li>"
             "<li><b>Negative sampling</b> (for role axioms): for each true <code>{a} ⊑ ∃r.{b}</code>, Box2EL draws "
             "random wrong partners b&prime; and penalises them if they are <i>not</i> at least a margin &delta; "
             "outside, so false pairs are actively pushed out.</li>"
             "<li><b>With many individuals</b> every pair is checked with its own two bumps. Individual a's arrow is "
             "reused in every one of a's links, so it has to be an arrow that sends all of a's true partners in and "
             "keeps the rest out. More individuals and links need a larger n to fit.</li></ul>")
    o.append("<div class='box note'><b>A new individual (mp-3).</b> No row in the point matrix, no bump: Box2EL "
             "cannot place it. The options are to add a random row and train it on mp-3's links (only possible if "
             "mp-3 has links to individuals the model already knows), or retrain everything. A material that comes "
             "with only a formula and properties, and no links, cannot be placed at all. In Box2EL's own "
             "ABox test (STRING protein interactions with GO as the TBox) every protein is already in the "
             "table.</div>")

    # ---------- Part B ----------
    o.append("<h2 class='pb'>Part B. K-Ont's individual encoding in detail</h2>")
    o.append("<p>K-Ont stores <b>no numbers per individual</b>. It has one shared encoder (MiniLM-L12, about 33 M "
             "weights) plus a small role module. Every individual's point is <i>computed</i>, in five steps:</p>")
    o.append("<div class='pipe'>"
             "<div class='st'><b>1. Verbalise</b>facts from the KG &rarr; a fixed-template text V(a)</div><div class='ar'>&rarr;</div>"
             "<div class='st'><b>2. Tokenise</b>WordPiece, lower-cased; LiFePO4 = 207 tokens (limit 256)</div><div class='ar'>&rarr;</div>"
             "<div class='st'><b>3. Encode</b>12 transformer layers, 12 heads; every token reads every other</div><div class='ar'>&rarr;</div>"
             "<div class='st'><b>4. Mean-pool</b>207 &times; 384 token vectors &rarr; one 384-number vector</div><div class='ar'>&rarr;</div>"
             "<div class='st'><b>5. Place</b>that vector is the point in the Poincaré ball, c = 1/384</div></div>")
    o.append("<h3>B1. Step 1: the text (real example, the exact string used in training)</h3>")
    o.append("<div class='two'><div><div class='sent'>" + e(P["sentence"]) + "</div></div><div>"
             "<ul><li><b>Built from the KG only</b> (<code>abox/verbalize.py</code>): one labelled line per fact, "
             "omitted if the fact is missing; nothing invented.</li>"
             "<li><b>Fixed field order</b>, identity and chemistry first, so the most important lines survive the "
             "token limit.</li>"
             "<li><b>Numbers rounded, units kept</b> (3.92 eV, 284.50 Å³).</li>"
             "<li><b>Links become text tails:</b> hasStructure is the line \"Structure: Crystal structure of "
             "LiFePO4\" here, and also a separate relation row (B5).</li>"
             "<li><b>Sites as counts</b>, never per-atom coordinates.</li>"
             "<li><b>Same ID &rarr; same string</b> at training and at query time, so the point never drifts.</li>"
             "<li>Crystals and elements get their own templates (crystal: type, space group, crystal system, "
             "lattice, volume, sites).</li></ul></div></div>")
    o.append("<h3>B2. Step 2: tokens (real)</h3>")
    o.append(f"<p>{P['tokens_n']} tokens in total; the first 40 and the last 12 are shown. The model is lower-cased, "
             "so the formula is cut into word pieces (highlighted): <code>LiFePO4</code> becomes "
             "<code>life ##po ##4</code>. The model does not \"see\" Li and Fe as elements in that line; it learns "
             "chemistry from the other lines (\"Chemical system: Fe-Li-O-P\", \"Sites: ... Fe:4\") and from "
             "training.</p><div>" + tok_html + "</div>")
    o.append("<h3>B3. Steps 3 and 4: the encoder and pooling</h3>")
    o.append("<p>Each token starts as a 384-number vector. Each of the 12 layers lets every token mix in information "
             "from every other token (self-attention), so \"3.92 eV\" is read together with \"Band gap\", and "
             "\"Fe-Li-O-P\" together with \"Stable: true\". After layer 12 there is one 384-number vector per token. "
             "<b>Mean pooling</b> averages them, column by column, into a single 384-number vector. The usual "
             "normalising layer of the sentence model is removed, so the vector length is free to carry meaning "
             "(depth in the hierarchy).</p>")
    o.append(img("f8_pool.png"))
    o.append("<h3>B4. Step 5: the point in the Poincaré ball</h3>")
    o.append(f"<p>The 384 numbers are used directly as a point in a Poincaré ball of curvature c = 1/384, i.e. radius "
             f"&radic;384 = {P['ball_radius']} (the HiT/OnT choice, so the ball encloses the region language-model "
             f"outputs occupy). Distance from the centre, the \"depth\" of a point:</p>"
             f"<div class='eq'>d0(x) = (2/√c) · artanh(√c · ||x||)\n"
             f"LiFePO4:  ||x|| = {P['x_euclid_norm']}   →   d0 = 2 × 19.6 × artanh(0.0510 × {P['x_euclid_norm']}) = "
             f"{P['x_d0']}</div>"
             "<p>Distances grow sharply toward the edge, which is what gives a tree room: the general classes sit "
             "nearer the centre and thousands of individuals spread out near the rim.</p>")
    o.append(img("f9_radial.png"))

    o.append("<h3 class='pb'>B5. Training rows: how many individuals are handled together</h3>")
    o.append("<p>Release run (<code>data/runs/full_grow5000_v2</code>): 5,000 materials, 5,000 crystals, 85 elements; "
             "<b>62,355 type rows</b> and <b>5,740 relation rows</b> (plus the TBox class rows), 3 epochs of 2,292 "
             "steps, batch 32, learning rate 1e-5, starting from OnT's released GALEN checkpoint "
             "(Hui97/OnT-MiniLM-L12-galen, a MiniLM-L12 already trained by OnT). The rows go through OnT's trainer.</p>")
    o.append("<table><tr><th>Row kind</th><th>JSON shape</th><th>Example</th><th>Loss</th></tr>"
             "<tr><td>Type row (one per negative)</td><td><code>{child, parent, negative}</code></td>"
             "<td>child = V(LiFePO4), parent = \"substance\", negative = \"crystal structure\" (or another class)</td>"
             "<td>contrastive + centripetal</td></tr>"
             "<tr><td>Hard-negative type row</td><td>same</td><td>same child and parent, negative = the text of a "
             "<b>different crystal from the same chemical system</b> (else the same space group)</td><td>same</td></tr>"
             "<tr><td>Relation row</td><td><code>{Concept, role, con}</code></td><td>Concept = V(LiFePO4), role = "
             "\"has structure\", con = V(its crystal). Also \"belongs to electrode\" and \"has structure family\"</td>"
             "<td>OnT existential loss: role rotation f<sub>r</sub>, order loss both ways</td></tr></table>")
    o.append(img("f11_losses.png"))
    o.append("<div class='eq'>contrastive  = max(0, d(x_child, x_parent) − d(x_child, x_negative) + 3.0)\n"
             "centripetal  = max(0, d0(x_parent) − d0(x_child) + 0.5)\n"
             "role map     f_r(v) = R(Θ_r)·v    192 two-D rotations computed from the role's text\n"
             "             (the paper adds a scaling k_r; the released OnT code computes it but does not apply it)\n"
             "relation row ∃r.D :  ½ [ L(x_∃r.D ≺ f_r(x_D)) + L(f_r(x_D) ≺ x_∃r.D) ]\n"
             "score(x ⊑ y) = −[ d(x, y) + λ (d0(y) − d0(x)) ]      λ = 0 for this run (picked on validation)</div>")
    o.append("<p><b>Negatives for relation rows</b> are not stored in the row: OnT's existential loss borrows the "
             "negatives of the type rows in the same batch. That is why the hard crystal negatives are injected as "
             "extra type rows (second line of the table): a confusable crystal then regularly appears as a negative "
             "next to the material.</p>")

    o.append("<h3>B6. What comes out: real numbers from the release model</h3>")
    o.append(img("f10_scores.png"))
    o.append(f"<p><b>Type:</b> LiFePO4 is nearest \"substance\" ({c['substance']['dist_to_LFP']:.1f}); the next "
             f"class is \"battery role\" at {c['battery role']['dist_to_LFP']:.1f}. Depth: substance d0 = "
             f"{c['substance']['d0']:.2f} &lt; LiFePO4 d0 = {P['x_d0']:.2f}, so the material is a leaf below its "
             f"class, as the centripetal loss demands. <b>Relation:</b> among 8 crystals from the same Fe-Li-P-O "
             f"system, LiFePO4's own crystal (Pnma) scores {own['score']:.2f}; the best wrong one scores "
             f"{best_other:.2f}.</p>")

    o.append("<h3>B7. Many individuals, and a new one</h3>")
    o.append(img("f12_new.png"))
    o.append(f"<p>We wrote a LiMnPO4 description in the same template (a material <b>not</b> in the graph), and "
             f"encoded it once. It lands {nl['d_to_LFP']:.2f} from LiFePO4, closer than any of the 600 graph "
             f"materials checked (nearest: {nn_other['formula']} at {nn_other['d']:.2f}); its nearest class is "
             f"\"substance\" ({nl['dist_to_classes']['substance']:.2f}) and its depth d0 = {nl['d0']:.2f} is at the "
             f"same leaf level as LiFePO4. No retraining, no new parameters.</p>")
    o.append("<div class='box warn'><b>Read this test correctly.</b> Apart from Mn for Fe, the LiMnPO4 text copies "
             "LiFePO4's numbers (band gap, lattice, voltage), so landing close to LiFePO4 is partly built in. It "
             "shows the <i>mechanism</i>: a new text gets a sensible point with no retraining. It is not a measure of "
             "accuracy. Accuracy on genuinely held-out individuals is measured elsewhere: battery right space group "
             "(Step 40), MUTAG and AIFB typing (Step 73), DBpedia and WordNet (Step 79).</div>")
    o.append("<table><tr><th>Situation</th><th>Box2EL</th><th>K-Ont</th></tr>"
             "<tr><td>Many individuals in one class</td><td>all points inside one box; the box stretches</td>"
             "<td>all points pulled near the class point and kept farther from the centre than it</td></tr>"
             "<tr><td>Individual in two classes</td><td>point in the overlap of two boxes</td>"
             "<td>two type rows: near both class points, outside both</td></tr>"
             "<tr><td>Which partner is linked</td><td>pair-specific bumps</td><td>one row per pair, with hard wrong "
             "crystals as negatives; the correct crystal's text must score best</td></tr>"
             "<tr><td>Similar individuals</td><td>unrelated rows unless axioms connect them</td>"
             "<td>similar text gives nearby points automatically (shared weights)</td></tr>"
             "<tr><td>Training on one individual</td><td>moves only its row and bump (and the boxes)</td>"
             "<td>moves the shared encoder, so related individuals move too</td></tr>"
             "<tr><td>New individual</td><td>no row: retrain</td><td>write its text, encode once</td></tr>"
             "<tr><td>Identical descriptions</td><td>separate rows, always distinct</td>"
             f"<td><b>identical points</b> (measured distance {P['identical_text_distance']:.1f})</td></tr></table>")

    # ---------- Part C ----------
    o.append("<h2 class='pb'>Part C. The four questions</h2>")
    o.append("<h3>C1. Why not apply the nominal reduction to every fact?</h3>"
             "<p>We do apply it to the facts that carry structure: type, hasStructure, battery role, structure "
             "family. We do not turn every small fact into its own axiom, for three reasons:</p>"
             "<ol><li><b>Scale:</b> the battery graph has about 100,000 sites, 600,000 bonds and tens of thousands of "
             "quantity nodes. One axiom per fact means millions of rows about things like \"bond 44127\" that "
             "drown the 5,000 materials.</li>"
             "<li><b>Nothing to read:</b> in K-Ont every node in an axiom is encoded from its text. "
             "<code>{bond-44127}</code> has no meaningful text; the information is the number (1.95 Å). Inside the "
             "material's description the encoder can read it.</li>"
             "<li><b>Numbers are not individuals:</b> \"band gap = 3.92 eV\" links an individual to a data value. "
             "<code>{mp-19017} ⊑ ∃hasBandGap.{3.92}</code> is not an EL++ axiom between individuals. Box2EL could "
             "not use these values either.</li></ol>")
    o.append("<h3>C2. Why is the text encoded as a whole?</h3>"
             "<ol><li>Each individual must be <b>one point</b>, so its facts must become one vector. The choice is "
             "averaging separately encoded facts, or encoding one text.</li>"
             "<li><b>Facts combine inside the encoder:</b> attention reads \"Fe-Li-O-P\", \"Stable: true\" and "
             "\"3.92 eV\" together. Averaging separate vectors cannot. Step 73 measured this: plain OnT, given the "
             "mean of class-name vectors, typed unseen individuals correctly 39% (MUTAG) and 0% (AIFB) of the time; "
             "K-Ont 100% and 80%.</li>"
             "<li><b>Same string, same point:</b> the exact string used in training is re-encoded at query time.</li>"
             "<li><b>The cost:</b> a 256-token limit. Hence the field order and no per-atom coordinates.</li></ol>")
    o.append("<h3>C3. What does \"parameter-table row\" mean?</h3>"
             "<p>Box2EL keeps a matrix with one row of n learned numbers per individual (Part A1). An individual's "
             "position <i>is</i> its row; it is not computed from anything. So the number of parameters grows with "
             "the number of individuals, and an individual without a row cannot be embedded. K-Ont has no such "
             "matrix: the same 33 M encoder weights compute every point from text, whether there are 10 or 10 "
             "million individuals.</p>")
    o.append("<h3>C4. Why are individuals not added to the class list?</h3>"
             "<p><code>concept_names.json</code> is the list of <b>candidate answers</b> OnT ranks when asked "
             "\"what is X under?\". Putting 5,000 materials on it would:</p>"
             "<ol><li>allow nonsense answers such as \"Substance ⊑ LiFePO4\" (every substance is LiFePO4): an "
             "individual is a member, not a category. Box2EL makes the same distinction: a nominal box has zero "
             "size because nothing else can be inside it;</li>"
             "<li>distort every class-hierarchy test, which would rank 12 real classes against 5,000 materials;</li>"
             "<li>blur two different jobs: classes are inner nodes with children; individuals are leaves.</li></ol>"
             "<p>Individuals are still points in the <b>same ball</b> as the classes and are trained to sit below "
             "them. They are just not on the list of possible parents.</p>")
    o.append("<div class='box key'><b>One-paragraph summary.</b> Box2EL converts facts about individuals into class "
             "axioms using one-member classes (C(a) &rarr; {a} ⊑ C; r(a,b) &rarr; {a} ⊑ ∃r.{b}). Each individual is a "
             "learned n-number point plus a learned bump arrow; a link holds when each side, shifted by its partner's "
             "bump, lands inside the role's Head or Tail box. Every individual is a stored row, so unseen "
             "individuals cannot be placed without retraining. K-Ont keeps the same two conversions but replaces "
             "{a} with a text description V(a). The point is computed by a shared language-model encoder (384 "
             "numbers, Poincaré ball) and there are no per-individual parameters. Membership is learned with OnT's "
             "contrastive and centripetal losses, links with OnT's role rotation plus hard negatives. K-Ont "
             "therefore places unseen individuals with one encoding pass; the price is that identical descriptions "
             "give identical points.</div>")
    o.append("<div class='box warn'><b>Limits to state honestly.</b> (1) Identical text gives identical points: in "
             "Step 73, AIFB's 176 people produced 135 distinct points. (2) The 256-token limit caps how many facts a "
             "description can hold. (3) K-Ont's relation rows were tested mainly on one-to-one links (one material, "
             "one crystal) plus the DBpedia and AIFB relation rows. Box2EL's bumps were built for many-to-many links "
             "like protein interactions, which K-Ont has not been tested on at that scale.</div>")
    o.append("<p class='sub'>Sources: Box2EL §3.1 (individuals as points, nominals as zero-volume boxes, parameter "
             "count), §3.2 (ABox-to-TBox rules, losses, bump regulariser, negative sampling), §4.3 (STRING / GO link "
             "prediction). OnT §3.1 (citation of Box2EL for ABox), §4.1-4.3 (verbalisation, losses, score), §5.1 "
             "(n = 200 for the re-run baselines). K-Ont: abox/verbalize.py, abox/rows.py, OnT/ont/hit.py, "
             "OnT/ont/hyperbolic.py, docs/explainers/probe_kont.py (real numbers). The 2-D Box2EL world is a hand-made "
             "illustration, not a trained model.</p>")
    o.append("</body></html>")
    return "\n".join(o)


def main():
    os.makedirs(FIG, exist_ok=True)
    for f in (fig_world, fig_bumps, fig_checks, fig_rank, fig_train, fig_without_bumps, fig_radial, fig_scores,
              fig_pool, fig_losses, fig_new):
        f()
    h = os.path.join(HERE, "G025_Individuals_Box2EL_vs_KOnt.html")
    p = os.path.join(HERE, "G025_Individuals_Box2EL_vs_KOnt.pdf")
    open(h, "w", encoding="utf-8").write(build())
    exe = CHROME if os.path.exists(CHROME) else EDGE
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={p}",
                    "file:///" + h.replace("\\", "/")], check=True, capture_output=True)
    print("wrote", p, os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
