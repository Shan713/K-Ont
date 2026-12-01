"""Extra figures for the K-Ont results report (data/paper_kont/report). Reuses the paper's style from make_figs.py.

    .venv-crystallm/Scripts/python.exe data/paper_kont/report/make_report_figs.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import make_figs as M  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = M.ROOT
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
J, S = M.J, M.S
INK, MUTED, KONT = M.INK, M.MUTED, M.KONT


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


# ---------------------------------------------------------------- heatmap: every method x every test set
def heatmap():
    rows = [("kanc", "K-Ont (final)", "desc"), ("kont", "K-Ont, no closure rows", "desc"),
            (None, "OnT family", None), ("ont0", "OnT released", "desc"), ("ont", "OnT-T (TBox-trained)", "desc"),
            ("bx", "OnT + Box2EL rewrite", "name"),
            (None, "Graph neural networks", None), ("rgcn", "R-GCN", "name"), ("compgcn", "CompGCN", "name"),
            ("joie", "JOIE", "name"), ("sage", "GraphSAGE + text", "desc"), ("gat", "GAT + text", "desc"),
            (None, "KG embeddings", None), ("transe", "TransE", "name"), ("rotate", "RotatE", "name"),
            ("complex", "ComplEx", "name"),
            (None, "Text encoder", None), ("sbert", "SBERT zero-shot", "desc")]
    sets = [(r["ds"], r["set"]) for r in J["sets"]]
    meth = [r for r in rows if r[0]]
    V = np.full((len(rows), len(sets)), np.nan)
    import paper_tables as P   # noqa
    for j, (ds, key) in enumerate(sets):
        R = json.load(open(os.path.join(ROOT, "data", "expA", ds, "results.json")))
        for i, (a, _, mode) in enumerate(rows):
            if not a:
                continue
            v = P.rr(R, a, key)
            if v is not None:
                V[i, j] = v.mean()
    cmap = LinearSegmentedColormap.from_list("k", ["#FFFFFF", "#F6D3DD", "#D45C7D", "#8E0E32"])
    fig, ax = plt.subplots(figsize=(7.3, 4.4))
    ax.imshow(np.where(np.isnan(V), -1, V), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, (a, nm, _) in enumerate(rows):
        if not a:
            ax.axhspan(i - 0.5, i + 0.5, color="#F3F4F6")
            continue
        for j in range(len(sets)):
            v = V[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=4.6, color="#B0B6BF")
                continue
            col = np.nanmax(V[:, j])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.9,
                    color="white" if v > 0.62 else INK, fontweight="bold" if abs(v - col) < 5e-3 else "normal")
            if abs(v - col) < 5e-3:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
    ax.set_yticks(range(len(rows)), [nm for _, nm, _ in rows], fontsize=5.8)
    for t, (a, _, _) in zip(ax.get_yticklabels(), rows):
        if not a:
            t.set_fontweight("bold"), t.set_color(MUTED)
        if a == "kanc":
            t.set_color(KONT), t.set_fontweight("bold")
    ax.set_xticks(range(len(sets)), [f"{M.DSN[d]} · {M.SETN[k]}" for d, k in sets], rotation=50, ha="right", fontsize=5.6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    prev = None
    for j, (d, _) in enumerate(sets):
        if prev and d != prev:
            ax.axvline(j - 0.5, color="white", lw=2)
        prev = d
    ax.axhline(1.5, color=INK, lw=0.5)
    save(fig, "heatmap")
    return V, rows, sets


# ---------------------------------------------------------------- GALEN
def galen():
    G = S["galen"]
    ds = ["dbpedia", "wordnet", "aifb", "mutag", "battery"]
    arms = [("ont", "OnT-T (TBox-trained)", M.ONT), ("bx", "OnT + Box2EL rewrite", "#A4ABB5"), ("kanc", "K-Ont", KONT)]

    def get(task, nm):
        r = G.get(f"{task} | {nm}", {}).get("results", {})
        row = r.get("sentence_combined") or (list(r.values())[-1] if r else None)
        return row["MRR"] if row else np.nan
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.0))
    for ax, task, ref in ((axs[0], "prediction", get("prediction", "ont0")), (axs[1], "inference", get("inference", "ont0"))):
        w = 0.2
        for k, (a, nm, col) in enumerate(arms):
            v = [get(task, f"{d}/{a}_s0") for d in ds]
            ax.bar(np.arange(5) + (k - 1) * 0.26, v, 0.24, color=col, label=nm)
        ax.axhline(ref, color=INK, lw=0.8, ls="--")
        ax.text(4.55, ref, f" OnT released {ref:.3f}", fontsize=5.4, va="bottom", ha="right", color=INK)
        ax.set_xticks(range(5), [M.DSN[d] for d in ds], fontsize=6)
        ax.set_title(f"GALEN {task} MRR (after training on each KG)", fontsize=6.8)
        M.clean(ax, "y")
    axs[0].set_ylim(0.25, 0.36)
    axs[1].set_ylim(0, 0.036)
    axs[0].legend(ncol=4, fontsize=5.6, frameon=False, loc="lower center", bbox_to_anchor=(1.1, 1.1))
    save(fig, "galen")


# ---------------------------------------------------------------- hyperbolic space metrics
def space():
    rep = json.load(open(os.path.join(M.HP, "report.json")))
    items = [("Subclass axioms with child\nfarther out (of 16)", 12 / 16, 16 / 16, "12/16", "16/16"),
             ("Depth vs radius\n(Spearman)", 0.67, 0.81, "0.67", "0.81"),
             ("Held-out crystal: own family\nnearest of 9 classes", 0.30, 0.95, "30%", "95%"),
             ("10 nearest crystals\nshare the family", 0.85, 0.95, "85%", "95%"),
             ("Subclass edges rebuilt from\ndistances (MAP)", 0.40, 0.94, "0.40", "0.94"),
             ("Graph path length vs\ndistance (Spearman)", 0.43, 0.83, "0.43", "0.83")]
    fig, ax = plt.subplots(figsize=(7.16, 1.9))
    for i, (nm, b, k, lb, lk) in enumerate(items):
        ax.plot([b, k], [i, i], color="#E3C3CE", lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(b, i, s=30, color="#A4ABB5", zorder=2)
        ax.scatter(k, i, s=40, color=KONT, zorder=3)
        ax.text(b - 0.02, i, lb, ha="right", va="center", fontsize=5.6, color=MUTED)
        ax.text(k + 0.02, i, lk, ha="left", va="center", fontsize=5.8, color=KONT, fontweight="bold")
    ax.set_yticks(range(len(items)), [x[0] for x in items], fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlim(0.15, 1.08)
    ax.set_xlabel("score (1 = perfect)", fontsize=6)
    ax.scatter([], [], color="#A4ABB5", label="before (OnT-galen)")
    ax.scatter([], [], color=KONT, label="K-Ont")
    ax.legend(fontsize=5.8, frameon=False, loc="upper left")
    M.clean(ax, "x")
    ax.tick_params(axis="y", length=0)
    save(fig, "space_metrics")


# ---------------------------------------------------------------- battery KG checks
def battery():
    cats = ["Material\ntyping", "Crystal\ntyping", "Battery role\n(label removed)", "Structure family\n(label removed)",
            "Ontology rules\n(TBox MRR)"]
    arms = [("OnT-galen (start)", [0.0, 1.0, 0.67, 0.30, 0.28], "#A4ABB5"),
            ("K-Ont without TBox rows", [0.641, 0.639, 1.0, 0.977, 0.313], "#E7A4B6"),
            ("K-Ont", [1.0, 0.997, 1.0, 0.988, 0.969], KONT)]
    base = [None, None, 0.84, 0.47, None]
    fig, ax = plt.subplots(figsize=(7.16, 1.9))
    w = 0.26
    for k, (nm, v, col) in enumerate(arms):
        x = np.arange(5) + (k - 1) * w
        ax.bar(x, v, w * 0.92, color=col, label=nm)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.02, f"{vi:.2f}".rstrip("0").rstrip(".") if vi not in (0, 1) else f"{vi:.0f}", ha="center",
                    fontsize=5.2, color=INK)
    for i, b in enumerate(base):
        if b:
            ax.plot([i - 0.42, i + 0.42], [b, b], color=INK, lw=0.8, ls=":")
            ax.text(i + 0.43, b, "majority", fontsize=4.8, color=MUTED, va="center")
    ax.set_xticks(range(5), cats, fontsize=6)
    ax.set_ylim(0, 1.15), ax.set_ylabel("accuracy / MRR", fontsize=6)
    ax.legend(ncol=3, fontsize=5.8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    M.clean(ax, "y")
    save(fig, "battery")


# ---------------------------------------------------------------- other domains
def domains():
    clfs = ["LogReg", "RandomForest", "SVM", "GradBoost", "MLP"]
    feats = [("base", "untrained encoder", "#C9CED6"), ("ont", "OnT", M.ONT), ("kont", "K-Ont", KONT)]
    D = [("heart", "Heart disease (303 patients)"), ("aifb", "AIFB (176 researchers)"), ("mutag", "MUTAG (340 compounds)"),
         ("malware", "PE malware (1,000 programs)")]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.0), sharey=False)
    for ax, (d, title) in zip(axs, D):
        R = json.load(open(os.path.join(ROOT, "data", d, "results.json")))["summary"]["mean"]
        for k, (f, nm, col) in enumerate(feats):
            v = [R[c][f]["auc"][0] if isinstance(R[c][f]["auc"], list) else R[c][f]["auc"] for c in clfs]
            ax.scatter(v, np.arange(5) + (k - 1) * 0.18, color=col, s=14, zorder=3, label=nm,
                       edgecolor="white", lw=0.3)
        ax.set_yticks(range(5), ["LogReg", "RF", "SVM", "GBoost", "MLP"] if d == "heart" else [""] * 5, fontsize=5.8)
        ax.set_title(title, fontsize=6.2)
        ax.set_xlabel("AUC (embedding only)", fontsize=5.6)
        ax.tick_params(axis="x", labelsize=5.4)
        M.clean(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()
    axs[0].legend(ncol=3, fontsize=5.8, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.13))
    fig.tight_layout(w_pad=0.6)
    save(fig, "domains_auc")

    # unseen-individual typing + heart missing columns
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.16, 1.85), gridspec_kw={"width_ratios": [1, 1.25]})
    names = ["Heart\n(patient)", "MUTAG\n(compound)", "AIFB\n(research group)"]
    ont = [0.0, json.load(open(os.path.join(ROOT, "data", "mutag", "typing.json")))["ont"], 0.0]
    ka = json.load(open(os.path.join(ROOT, "data", "aifb", "typing.json")))["kont"]
    km = json.load(open(os.path.join(ROOT, "data", "mutag", "typing.json")))["kont"]
    kont = [1.0, float(np.mean(list(km.values()))), float(np.mean(list(ka.values())))]
    x = np.arange(3)
    ax.bar(x - 0.18, ont, 0.34, color=M.ONT, label="OnT")
    ax.bar(x + 0.18, kont, 0.34, color=KONT, label="K-Ont")
    for xi, a, b in zip(x, ont, kont):
        ax.text(xi - 0.18, a + 0.02, f"{a:.0%}", ha="center", fontsize=5.4)
        ax.text(xi + 0.18, b + 0.02, f"{b:.0%}", ha="center", fontsize=5.4, color=KONT, fontweight="bold")
    ax.set_xticks(x, names, fontsize=5.8), ax.set_ylim(0, 1.15)
    ax.set_title("Unseen individual placed under its class (top-1)", fontsize=6.4)
    ax.legend(fontsize=5.6, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    M.clean(ax, "y")
    T = json.load(open(os.path.join(ROOT, "data", "heart", "report", "tests_summary.json")))["mean"]["missing"]
    for k, (cond, lab) in enumerate((("hide cp+thal", "2 columns hidden"), ("hide cp+thal+ca", "3 columns hidden"))):
        d = [T[cond][c]["raw+kont"]["auc"] - T[cond][c]["raw"]["auc"] for c in clfs]
        bx.bar(np.arange(5) + (k - 0.5) * 0.36, d, 0.34, color=[KONT, "#D45C7D"][k], label=lab)
    bx.axhline(0, color=INK, lw=0.6)
    bx.set_xticks(range(5), ["LogReg", "RF", "SVM", "GBoost", "MLP"], fontsize=5.8)
    bx.set_ylabel("AUC gain from adding K-Ont", fontsize=5.8)
    bx.set_title("Heart disease with columns missing: table + K-Ont vs table", fontsize=6.4)
    bx.legend(fontsize=5.6, frameon=False)
    M.clean(bx, "y")
    fig.tight_layout(w_pad=1.2)
    save(fig, "domains_typing")


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ROOT, "expA"))
    heatmap()
    M.fig_main(rows_arms=False, out=FIG)
    M.fig_tally(rows_arms=False, out=FIG)
    galen()
    space()
    battery()
    domains()
    print(sorted(os.listdir(FIG)))
