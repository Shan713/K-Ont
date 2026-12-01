"""Figures for the K-Ont-only paper (data/paper_kont). Every number is read from the experiment outputs:
data/expA/paper_tables.json, data/expA/summary.json, data/hyperbolic_proof/{map2d.npz,map_labels.json,report.json}.

    .venv-crystallm/Scripts/python.exe data/paper_kont/make_figs.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXA = os.path.join(ROOT, "data", "expA")
HP = os.path.join(ROOT, "data", "hyperbolic_proof")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

# one palette for the whole paper
KONT = "#B3123F"      # K-Ont (crimson)
ONT = "#5B6573"       # OnT family (slate)
GNN = "#1C7C7D"       # graph neural networks (teal)
KGE = "#D08A1E"       # KG embeddings (amber)
SBERT = "#9AA3AE"     # SBERT zero-shot (grey)
ROWS = "#6A4C9C"      # encoders trained on K-Ont's rows (violet)
INK, MUTED, GRID = "#1D2129", "#5B6472", "#E6E8EC"
WIN, TIE, LOSS = "#2E8B57", "#C9CED6", "#C0392B"
FAMC = {"OnT family": ONT, "KG embeddings": KGE, "Graph neural networks": GNN, "SBERT zero-shot": SBERT,
        "Trained on K-Ont's rows": ROWS}
FAMS = {"OnT family": "OnT family", "KG embeddings": "KG embeddings", "Graph neural networks": "GNNs",
        "SBERT zero-shot": "SBERT (zero-shot)", "Trained on K-Ont's rows": "Encoders on K-Ont's rows*"}
DSN = {"dbpedia": "DBpedia", "wordnet": "WordNet", "aifb": "AIFB", "mutag": "MUTAG", "battery": "Battery"}
SETN = {"T1|seen": "type · seen", "T1|unseen": "type · unseen", "T1|unseen_class": "type · unseen class",
        "T2|seen": "relation · seen", "T2|unseen": "relation · unseen", "T3|unseen": "inference · unseen"}
LAB = {"ont0": "OnT", "ont": "OnT-T", "bx": "Box2EL-rw", "transe": "TransE", "rotate": "RotatE", "complex": "ComplEx",
       "rgcn": "R-GCN", "compgcn": "CompGCN", "joie": "JOIE", "sage": "SAGE", "gat": "GAT", "sbert": "SBERT",
       "hit": "HiT", "bienc": "Bi-enc."}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#9AA0AA",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
J = json.load(open(os.path.join(EXA, "paper_tables.json")))
S = json.load(open(os.path.join(EXA, "summary.json")))


def clean(ax, grid="x"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)


# ------------------------------------------------------------------ 1. architecture
def box(ax, x, y, w, h, title, lines=(), fc="#FFFFFF", ec=INK, tc=INK, fs=6.6, lfs=5.4, r=0.06, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.01,rounding_size={r}", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal")
    for k, l in enumerate(lines):
        ax.text(x + 0.08, y + h - 0.36 - k * 0.19, l, ha="left", va="top", fontsize=lfs, color=tc if fc != "#FFFFFF" else MUTED)


def arrow(ax, a, b, col=INK, rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=lw, color=col,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_arch():
    fig, ax = plt.subplots(figsize=(7.16, 3.1))
    ax.set_xlim(0, 14.4), ax.set_ylim(0, 6.2), ax.axis("off")
    for x, t in ((0.1, "1  Inputs"), (3.05, "2  Verbalise"), (6.0, "3  Training rows"), (9.45, "4  Encode"),
                 (12.3, "5  Score")):
        ax.add_patch(Circle((x + 0.13, 6.02), 0.13, color=KONT))
        ax.text(x + 0.13, 6.02, t[0], fontsize=5.8, color="white", ha="center", va="center", fontweight="bold")
        ax.text(x + 0.34, 6.02, t[3:], fontsize=7, fontweight="bold", color=INK, va="center")
    T, L = 6.1, 5.0
    # inputs
    box(ax, 0.1, 4.1, 2.6, 1.6, "Ontology (TBox)", ["darts player ⊑ athlete", "athlete ⊑ agent",
                                                     "EL axioms, normal forms"], fc="#F3F4F6", ec=ONT, fs=T, lfs=L)
    box(ax, 0.1, 0.15, 2.6, 3.65, "Knowledge graph", ["DartsPlayer(René Eidams)", "isAbout(S. Decker,",
                                                             "        semantic web)", "hasStructure(m, x)",
                                                             "+ each individual's", "   attribute facts", "",
                                                             "individuals never seen", "in training enter the",
                                                             "same way (inductive)"], fc="#F3F4F6", ec=ONT, fs=T, lfs=L)
    # verbaliser
    ax.add_patch(FancyBboxPatch((3.05, 0.15), 2.55, 4.85, boxstyle="round,pad=0.01,rounding_size=0.06", fc="white",
                                ec=KONT, lw=0.9))
    ax.text(4.325, 4.88, "Individual → description", fontsize=T, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(3.16, 4.5, "René Eidams (born 8 May\n1989) is a German\ndarts player.", fontsize=5.0, color=INK,
            va="top", style="italic")
    ax.text(3.16, 3.55, "Person: Stefan Decker\nPublications: 39\nYears: 1996 to 2006\nTitles: On2broker in a ...",
            fontsize=5.0, color=INK, va="top", style="italic")
    ax.text(3.16, 2.25, "• label + attribute lines\n• test targets removed\n  (type, target relation)\n"
            "• no per-individual\n  parameters", fontsize=5.0, color=MUTED, va="top")
    # rows
    rows = [("TBox replay  (15%)", "C ⊑ D   vs   C ⊑ N", ONT),
            ("Type rows", "desc(a) ⊑ C   vs  sibling, random", KONT),
            ("Relation rows", "desc(a) ⊑ ∃r . desc(b)  (rotation)", KONT),
            ("In-batch negatives", "desc(aᵢ) vs ∃r.desc(bⱼ), same r", KONT),
            ("Closure rows", "desc(a) ⊑ entailed ancestor", KONT)]
    ys = [5.0, 4.15, 3.3, 2.45, 1.6]
    for (t, sub, c), yy in zip(rows, ys):
        ax.add_patch(FancyBboxPatch((6.0, yy), 3.1, 0.68, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc="#F3F4F6" if c == ONT else "#FBEAEF", ec=c, lw=0.8))
        ax.text(6.1, yy + 0.48, t, fontsize=5.9, fontweight="bold", color=INK, va="center")
        ax.text(6.1, yy + 0.2, sub, fontsize=5.0, color=MUTED, va="center")
    box(ax, 6.0, 0.15, 3.1, 1.05, "Reasoner", ["ancestors of each training", "individual's stated types"],
        fc="#F3F4F6", ec=ONT, fs=T, lfs=L)
    # encoder
    box(ax, 9.45, 3.95, 2.5, 1.75, "Text encoder", ["MiniLM-L12, 33 M params", "initialised from OnT-galen",
                                                          "mean pool → 384-d", "no new parameters"], fc="white", ec=INK, fs=T, lfs=L)
    cx, cy, R = 10.7, 1.85, 1.45
    ax.add_patch(Circle((cx, cy), R, fc="#FBF2F5", ec=KONT, lw=1.0))
    for rr in (0.5, 1.0):
        ax.add_patch(Circle((cx, cy), rr, fc="none", ec="#E3C3CE", lw=0.5, ls=":"))
    P = [(cx - 0.05, cy + 0.15, "agent"), (cx + 0.35, cy + 0.5, "athlete"), (cx + 0.62, cy + 0.85, "darts player")]
    ax.plot([p[0] for p in P], [p[1] for p in P], color=INK, lw=0.5)
    for x, y, n in P:
        ax.plot(x, y, "D", ms=3.2, color=INK)
        ax.text(x - 0.08, y + 0.02, n, fontsize=4.7, color=INK, ha="right", va="bottom")
    ax.plot(cx + 0.85, cy + 1.08, "o", ms=3.4, color=KONT)
    ax.text(cx + 0.85, cy + 1.2, "René E.", fontsize=4.7, color=KONT, va="bottom", ha="center")
    ax.plot(cx - 0.95, cy - 0.55, "o", ms=3.4, color=KONT)
    ax.plot(cx - 0.35, cy - 0.95, "s", ms=3.2, color=GNN)
    ax.annotate("", (cx - 0.4, cy - 0.92), (cx - 0.92, cy - 0.6),
                arrowprops=dict(arrowstyle="-|>", color=GNN, lw=0.6, mutation_scale=5, connectionstyle="arc3,rad=0.35"))
    ax.text(cx - 0.3, cy - 1.12, "∃r.b = fᵣ(b)", fontsize=4.7, color=GNN)
    ax.text(cx, cy - R - 0.08, "Poincaré ball  (c = 1/d)", fontsize=5.0, color=MUTED, ha="center", va="top")
    # scores
    box(ax, 12.3, 3.95, 2.0, 1.75, "Subsumption", ["−d(x,C) − λ(‖C‖−‖x‖)", "", "T1 type prediction", "T3 type inference"],
        fc="white", ec=INK, fs=T, lfs=4.9)
    box(ax, 12.3, 1.85, 2.0, 1.8, "Existential", ["−d(x, fᵣ(b))", "or text \"r some b\"", "", "T2 relation prediction"],
        fc="white", ec=INK, fs=T, lfs=4.9)
    box(ax, 12.3, 0.15, 2.0, 1.4, "Ontology kept", ["GALEN prediction", "and inference", "(OnT's evaluator)"],
        fc="white", ec=INK, fs=T, lfs=4.9)
    # arrows
    arrow(ax, (2.7, 5.34), (6.0, 5.34))
    arrow(ax, (2.7, 2.1), (3.05, 2.1))
    for yy in ys[1:]:
        arrow(ax, (5.6, 2.9), (6.0, yy + 0.34), col=KONT, lw=0.7)
    arrow(ax, (7.55, 1.2), (7.55, 1.6), col=ONT)
    arrow(ax, (9.1, 3.6), (9.45, 4.6))
    arrow(ax, (10.7, 3.95), (10.7, 3.32))
    arrow(ax, (11.95, 4.8), (12.3, 4.8))
    arrow(ax, (12.02, 2.4), (12.3, 2.6))
    arrow(ax, (11.85, 1.0), (12.3, 0.85))
    fig.savefig(os.path.join(FIG, "fig_arch.pdf"))
    fig.savefig(os.path.join(FIG, "fig_arch.png"))
    plt.close(fig)


# ------------------------------------------------------------------ 2. main comparison (dot plot)
def fig_main(rows_arms=True, out=None):
    out = out or FIG
    rows = J["sets"]
    fams = ["OnT family", "Graph neural networks", "KG embeddings", "SBERT zero-shot"] + \
        (["Trained on K-Ont's rows"] if rows_arms else [])
    mk = {"OnT family": "D", "Graph neural networks": "s", "KG embeddings": "^", "SBERT zero-shot": "o",
          "Trained on K-Ont's rows": "P"}
    fig, ax = plt.subplots(figsize=(7.16, 3.6))
    y, ticks, labels, prev, ds_mid = 0, [], [], None, {}
    ys = []
    for r in rows:
        if prev and r["ds"] != prev:
            y += 0.7
        prev = r["ds"]
        ys.append(y)
        ds_mid.setdefault(r["ds"], []).append(y)
        y += 1
    for r, yy in zip(rows, ys):
        vals = [r[f]["MRR"] for f in fams[:4] if r[f]]
        best = max(vals)
        ax.plot([min(vals + [r["kanc"]]), max(vals + [r["kanc"]])], [yy, yy], color=GRID, lw=2.2, zorder=1,
                solid_capstyle="round")
        for k, f in enumerate(fams):
            c = r[f]
            if c is None:
                continue
            hollow = f == "Trained on K-Ont's rows"
            ax.scatter(c["MRR"], yy, marker=mk[f], s=22 if not hollow else 26, zorder=3,
                       facecolor="white" if hollow else FAMC[f], edgecolor=FAMC[f], lw=0.9 if hollow else 0.4)
        ax.scatter(r["kanc"], yy, marker="o", s=46, color=KONT, edgecolor="white", lw=0.7, zorder=4)
        ind = r["All baselines not trained on K-Ont's rows"]
        sym = {"win": "▲", "tie": "●", "loss": "▼"}[ind["verdict"]]
        col = {"win": WIN, "tie": "#8A919C", "loss": LOSS}[ind["verdict"]]
        ax.text(1.035, yy, sym, color=col, fontsize=6.5, va="center", ha="center", transform=ax.get_yaxis_transform())
        d = ind["diff"][0]
        ax.text(1.085, yy, f"{d:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00"), color=col, fontsize=5.8, va="center", ha="left", transform=ax.get_yaxis_transform())
        ticks.append(yy)
        labels.append(SETN[r["set"]] + f"  (n={r['n']:,})")
    ax.set_yticks(ticks, labels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("MRR (mean of 3 seeds; filtered ranking)")
    for ds, v in ds_mid.items():
        ax.text(-0.36, np.mean(v), DSN[ds], transform=ax.get_yaxis_transform(), fontsize=7, fontweight="bold",
                color=INK, ha="right", va="center")
    ax.text(1.06, -1.3, "K-Ont vs best\nindependent" if rows_arms else "K-Ont vs\nbest baseline", transform=ax.get_yaxis_transform(), fontsize=5.6, color=MUTED,
            ha="center", va="bottom")
    clean(ax, "x")
    ax.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], marker="o", ls="", color=KONT, ms=6, label="K-Ont")] + \
        [plt.Line2D([], [], marker=mk[f], ls="", ms=4.6, markerfacecolor="white" if f == "Trained on K-Ont's rows" else FAMC[f],
                    markeredgecolor=FAMC[f], label="best of " + FAMS[f] if f not in ("SBERT zero-shot",) else FAMS[f])
         for f in fams]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=6, frameon=False, fontsize=6,
              handletextpad=0.2, columnspacing=1.0)
    fig.savefig(os.path.join(out, "fig_main.pdf"))
    fig.savefig(os.path.join(out, "fig_main.png"))
    plt.close(fig)


# ------------------------------------------------------------------ 3. win/tie/loss bars + coverage
def fig_tally(rows_arms=True, out=None):
    out = out or FIG
    T, C = J["tally"], J["coverage"]
    order = ["OnT family", "Graph neural networks", "KG embeddings", "SBERT zero-shot",
             "All baselines not trained on K-Ont's rows"] + (["Trained on K-Ont's rows"] if rows_arms else [])
    names = ["OnT family (3)", "GNNs (5)", "KG embeddings (3)", "SBERT zero-shot",
             "All 12 independent" if rows_arms else "All 12 baselines"] + (["Encoders on\nK-Ont's rows* (2)"] if rows_arms else [])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.16, 1.75), gridspec_kw={"width_ratios": [1.55, 1]})
    for i, f in enumerate(order):
        t, left = T[f], 0
        for k, col in (("win", WIN), ("tie", TIE), ("loss", LOSS), ("n/a", "#FFFFFF")):
            v = t[k]
            if not v:
                continue
            ax.barh(i, v, left=left, color=col, edgecolor="#C9CED6" if k == "n/a" else "white", lw=0.6,
                    hatch="////" if k == "n/a" else None, height=0.68)
            if v >= 1:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=6,
                        color="white" if k in ("win", "loss") else INK)
            left += v
    ax.set_yticks(range(len(order)), names, fontsize=6.2)
    ax.invert_yaxis()
    ax.axhline(3.5, color="#9AA0AA", lw=0.5, ls="--")
    ax.set_xlim(0, 17)
    ax.set_xlabel("test sets (of 17): K-Ont significantly better / tied / worse / not answerable")
    clean(ax, None)
    ax.tick_params(axis="y", length=0)
    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in ((WIN, "K-Ont better"), (TIE, "tie"), (LOSS, "K-Ont worse"))] + \
        [plt.Rectangle((0, 0), 1, 1, fc="white", ec="#C9CED6", hatch="////", label="n/a")]
    ax.legend(handles=h, ncol=4, fontsize=5.8, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    # coverage
    meths = ["kanc", "ont0", "bx", "sage", "gat", "sbert", "rgcn", "compgcn", "joie", "transe", "rotate", "complex"]
    nm = ["K-Ont", "OnT", "Box2EL-rw", "GraphSAGE", "GAT", "SBERT", "R-GCN", "CompGCN", "JOIE", "TransE", "RotatE", "ComplEx"]
    col = [KONT, ONT, ONT, GNN, GNN, SBERT, GNN, GNN, GNN, KGE, KGE, KGE]
    bx.bar(range(len(meths)), [C[m] for m in meths], color=col, width=0.7)
    for i, m in enumerate(meths):
        bx.text(i, C[m] + 0.3, C[m], ha="center", fontsize=5.6, color=INK)
    bx.set_xticks(range(len(meths)), nm, rotation=55, ha="right", fontsize=5.6)
    bx.set_ylim(0, 19.5), bx.set_ylabel("test sets answerable", fontsize=6.2)
    bx.axhline(17, color="#9AA0AA", lw=0.5, ls="--")
    bx.text(11.4, 17.3, "all 17", fontsize=5.4, color=MUTED, ha="right")
    clean(bx, "y")
    bx.set_title("per-name models cannot embed unseen individuals", fontsize=6.4, color=MUTED)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(out, "fig_tally.pdf"))
    fig.savefig(os.path.join(out, "fig_tally.png"))
    plt.close(fig)


# ------------------------------------------------------------------ 4. geometry decision test (forest plot)
def fig_geo():
    G = J["geometry"]
    pairs = ["SBERT start, 384-d", "OnT start, 384-d", "SBERT start, 32-d"]
    pc = {"SBERT start, 384-d": "#3B6EA8", "OnT start, 384-d": KONT, "SBERT start, 32-d": "#D08A1E"}
    sets = []
    for g in G:
        k = (g["ds"], g["set"])
        if k not in sets:
            sets.append(k)
    fig, ax = plt.subplots(figsize=(3.45, 3.6))
    yy, ticks, labs, prev = 0, [], [], None
    for k in sets:
        if prev and k[0] != prev:
            yy += 0.5
        prev = k[0]
        for j, p in enumerate(pairs):
            g = next(x for x in G if (x["ds"], x["set"]) == k and x["pair"] == p)
            y = yy + (j - 1) * 0.24
            m, lo, hi = g["diff"]
            sig = g["verdict"] != "tie"
            ax.plot([lo, hi], [y, y], color=pc[p], lw=0.9, alpha=1 if sig else 0.45)
            ax.scatter(m, y, s=10 if sig else 7, color=pc[p] if sig else "white", edgecolor=pc[p], lw=0.7, zorder=3)
        ticks.append(yy)
        labs.append(f"{DSN[k[0]]} · {SETN[k[1]]}")
        yy += 1
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(ticks, labs, fontsize=5.6)
    ax.invert_yaxis()
    ax.set_xlabel("MRR, hyperbolic − Euclidean (95% CI)", fontsize=6.4)
    ax.text(0.98, 1.01, "hyperbolic better →", transform=ax.transAxes, ha="right", fontsize=5.6, color=MUTED)
    ax.text(0.02, 1.01, "← Euclidean better", transform=ax.transAxes, ha="left", fontsize=5.6, color=MUTED)
    clean(ax, "x")
    ax.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], marker="o", color=pc[p], ms=3.5, lw=0.9, label=p) for p in pairs]
    ax.legend(handles=h, fontsize=5.4, frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.12), ncol=3,
              title="matched pair (filled = significant)", title_fontsize=5.4, columnspacing=0.8, handlelength=1.4)
    fig.savefig(os.path.join(FIG, "fig_geo.pdf"))
    fig.savefig(os.path.join(FIG, "fig_geo.png"))
    plt.close(fig)


# ------------------------------------------------------------------ 5. Poincare maps (radial zoom) + depth
FAM_COL = {"LayeredOxideStructure": "#1f77b4", "SpinelStructure": "#d62728", "RockSaltStructure": "#8c564b",
           "OlivineStructure": "#2ca02c", "NASICONStructure": "#ff7f0e", "GarnetStructure": "#9467bd",
           "PerovskiteStructure": "#e377c2", "LGPSTypeStructure": "#17becf", "ArgyroditeStructure": "#bcbd22"}
FAM_NAME = {"LayeredOxideStructure": "layered oxide", "SpinelStructure": "spinel", "RockSaltStructure": "rock salt",
            "OlivineStructure": "olivine", "NASICONStructure": "NASICON", "GarnetStructure": "garnet",
            "PerovskiteStructure": "perovskite", "LGPSTypeStructure": "LGPS-type", "ArgyroditeStructure": "argyrodite"}
SHOW = {"structure family", "battery role", "oxide structure family", "polyanion structure family",
        "positive electrode role", "negative electrode role", "substance", "crystal structure", "chemical element"}


def fig_disk():
    z = np.load(os.path.join(HP, "map2d.npz"))
    lab = json.load(open(os.path.join(HP, "map_labels.json"), encoding="utf-8"))
    rep = json.load(open(os.path.join(HP, "report.json"), encoding="utf-8"))
    c = rep["curvature"]
    m = {t: {k[len(t) + 1:]: z[k] for k in z.files if k.startswith(t + "_")} for t in ("base", "kont")}
    Z0, Z1 = 10.0, 20.0

    def tf(xy):
        r = np.linalg.norm(xy, axis=1, keepdims=True)
        d0 = 2 / np.sqrt(c) * np.arctanh(np.clip(r, 0, 1 - 1e-9))
        return xy / np.maximum(r, 1e-12) * np.clip((d0 - Z0) / (Z1 - Z0), 0, 1)

    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.75))
    for ax, t, title in ((axs[0], "base", "Before: OnT-galen (no ABox training)"), (axs[1], "kont", "After: K-Ont")):
        mm = m[t]
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.9, color="#8A919C"))
        for d in (12, 14, 16, 18):
            r = (d - Z0) / (Z1 - Z0)
            ax.add_patch(plt.Circle((0, 0), r, fill=False, lw=0.35, ls=":", color="#C3C8D0"))
            ax.text(0.02, -r + 0.01, f"{d}", fontsize=4.8, color="#9AA0AA", ha="left", va="bottom")
        Mx, Xx, Ex, Cx = tf(mm["M"]), tf(mm["X"]), tf(mm["E"]), tf(mm["C"])
        ax.scatter(Mx[:, 0], Mx[:, 1], s=0.6, c="#D7DAE0", lw=0, zorder=1)
        role = [lab["material_role"][i] for i in mm["M_idx"]]
        for rl, col, nm in (("PositiveElectrode", "#B3123F", "materials: cathode"), ("NegativeElectrode", "#1C7C7D", "materials: anode")):
            i = [n for n, x in enumerate(role) if x == rl]
            ax.scatter(Mx[i, 0], Mx[i, 1], s=1.4, c=col, lw=0, zorder=2, alpha=0.8, label=nm)
        ax.scatter(Ex[:, 0], Ex[:, 1], s=3, c="#3A3F4B", lw=0, zorder=2, label="elements")
        fam = [lab["crystal_family"][i] for i in mm["X_idx"]]
        for f, col in FAM_COL.items():
            i = [n for n, x in enumerate(fam) if x == f]
            ax.scatter(Xx[i, 0], Xx[i, 1], s=4, c=col, lw=0, zorder=3, label="crystals: " + FAM_NAME[f])
        cls = lab["classes"]
        for ch, pa in lab["tbox"]:
            a, b = Cx[cls.index(ch)], Cx[cls.index(pa)]
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#4A505C", lw=0.5, zorder=4)
        for n, cl in enumerate(cls):
            lv = lab["class_level"][cl]
            ax.scatter(*Cx[n], s=13, marker="D", c={0: INK, 1: "#6B7380", 2: "#B8891F"}[lv], edgecolors="white",
                       lw=0.4, zorder=5)
            if t == "kont" and cl in SHOW:
                ang = np.arctan2(Cx[n][1], Cx[n][0])
                ax.annotate(cl, Cx[n], fontsize=4.6, xytext=(-3 if np.cos(ang) < 0 else 3, 2), textcoords="offset points",
                            ha="right" if np.cos(ang) < 0 else "left", color=INK, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
        ax.scatter([0], [0], marker="+", c=INK, s=14, zorder=6)
        ax.set_xlim(-1.03, 1.03), ax.set_ylim(-1.03, 1.03), ax.set_aspect("equal"), ax.axis("off")
        ax.set_title(title, fontsize=7.4, color=INK)
    h, l = axs[1].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="D", ls="", color="#B8891F", ms=1.3))
    l.append("ontology classes (+ subclass edges)")
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=5.3, markerscale=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(wspace=0.02, bottom=0.16)
    fig.savefig(os.path.join(FIG, "fig_disk.pdf"))
    fig.savefig(os.path.join(FIG, "fig_disk.png"))
    plt.close(fig)

    # depth by level
    has_child = {pa for _, pa in lab["tbox"]}
    group = {cl: ("tree roots" if cl in has_child else "type classes") if lab["class_level"][cl] == 0 else
             ("families / roles" if lab["class_level"][cl] == 1 else "leaf families") for cl in lab["classes"]}
    levels = ["tree roots", "families / roles", "leaf families", "elements", "materials", "crystals"]
    fig, ax = plt.subplots(figsize=(3.45, 1.85))
    for off, t, col in ((-0.18, "base", "#A4ABB5"), (0.18, "kont", KONT)):
        per = rep[t]["depth_per_class"]
        for x, lv in enumerate(levels):
            if lv in ("elements", "materials", "crystals"):
                v = m[t]["d0_" + {"elements": "E", "materials": "M", "crystals": "X"}[lv]].tolist()
            else:
                v = [per[cl] for cl in lab["classes"] if group[cl] == lv]
            ax.boxplot([v], positions=[x + off], widths=0.3, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=col, color=col, lw=0.6), medianprops=dict(color="white", lw=0.9),
                       whiskerprops=dict(color=col, lw=0.6), capprops=dict(color=col, lw=0.6))
    ax.set_xticks(range(len(levels)), ["tree\nroots", "families\n/ roles", "leaf\nfamilies", "elements", "materials", "crystals"],
                  fontsize=5.8)
    ax.axvline(2.5, color="#C3C8D0", lw=0.5, ls="--")
    ax.text(1.0, 19.6, "ontology classes", fontsize=5.6, color=MUTED, ha="center")
    ax.text(4.0, 19.6, "KG individuals", fontsize=5.6, color=MUTED, ha="center")
    ax.set_ylabel("distance from origin", fontsize=6.2)
    ax.set_ylim(11, 20.2)
    ax.plot([], [], color="#A4ABB5", lw=5, label="OnT-galen (before)")
    ax.plot([], [], color=KONT, lw=5, label="K-Ont")
    ax.legend(fontsize=5.6, frameon=False, loc="lower right")
    clean(ax, "y")
    fig.savefig(os.path.join(FIG, "fig_depth.pdf"))
    fig.savefig(os.path.join(FIG, "fig_depth.png"))
    plt.close(fig)


# ------------------------------------------------------------------ 6. ablations: input and closure rows
def fig_ablation():
    sets = [("dbpedia", "T1|unseen"), ("dbpedia", "T3|unseen"), ("wordnet", "T1|unseen"), ("wordnet", "T3|unseen"),
            ("aifb", "T3|unseen")]
    arms = [("bx/name", "Box2EL rewrite (names)", "#A4ABB5"), ("kont/name", "K-Ont, names only", "#E7A4B6"),
            ("kont/desc", "K-Ont, descriptions", "#D45C7D"), ("kanc/desc", "+ closure rows (final)", KONT)]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    w = 0.2
    for j, (a, nm, col) in enumerate(arms):
        v = [S[d][k][a]["MRR"] for d, k in sets]
        sd = [S[d][k][a]["sd"] for d, k in sets]
        x = np.arange(len(sets)) + (j - 1.5) * w
        ax.bar(x, v, w * 0.92, color=col, label=nm, yerr=sd, error_kw=dict(lw=0.5, capsize=1, ecolor=INK))
        if a == "kanc/desc":
            for xi, vi, si in zip(x, v, sd):
                ax.text(xi, vi + si + 0.02, f"{vi:.2f}", ha="center", fontsize=5.2, color=KONT, fontweight="bold")
    ax.set_xticks(range(len(sets)), [f"{DSN[d]}\n" + SETN[k].replace(" · ", "\n") for d, k in sets], fontsize=5.9)
    ax.set_ylabel("MRR", fontsize=6.4), ax.set_ylim(0, 1.08)
    ax.legend(ncol=2, fontsize=5.6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    clean(ax, "y")
    fig.savefig(os.path.join(FIG, "fig_ablation.pdf"))
    fig.savefig(os.path.join(FIG, "fig_ablation.png"))
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        for f in sys.argv[1:]:
            globals()[f]()
        raise SystemExit
    fig_arch()
    fig_main()
    fig_tally()
    fig_geo()
    fig_disk()
    fig_ablation()
    print("figures ->", FIG, sorted(os.listdir(FIG)))
