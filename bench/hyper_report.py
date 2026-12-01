"""Tables + figure for the hyperbolic correctness benchmark (Step 79), from data/<ds>/hyper_eval.json.

    .venv-crystallm\\Scripts\\python bench\\hyper_report.py
    -> data/hyper_bench_summary.md, docs/diagrams/report/F6_hyperbolic_bench.png
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"ont0": "OnT (released)", "hit0": "HiT (released)", "ont": "OnT (TBox-trained)", "hit": "HiT (TBox-trained)",
         "kont": "K-Ont (ours)", "poinc": "Poincare emb.", "murp": "MuRP", "roth": "RotH"}
ORDER = ["poinc", "murp", "roth", "ont0", "hit0", "ont", "hit", "kont"]


def get(r, path):
    for p in path:
        if r is None or p not in r:
            return None
        r = r[p]
    return r


def group(R):
    """model family -> list of per-seed results"""
    g = {}
    for k, v in R.items():
        if not isinstance(v, dict) or "model" not in v:
            continue
        fam = k.split("_s")[0]
        g.setdefault(fam, []).append(v)
    return g


def cell(runs, path, pct=True, ci=True):
    vals = [get(r, path) for r in runs]
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
    if isinstance(vals[0], list):   # [mean, lo, hi]
        if len(vals) == 1:
            m, lo, hi = vals[0]
            return f"{f(m)} [{f(lo)}, {f(hi)}]" if ci else f(m)
        ms = [v[0] for v in vals]
        return f"{f(np.mean(ms))} ± {f(np.std(ms))}" if pct else f"{np.mean(ms):.3f} ± {np.std(ms):.3f}"
    if len(vals) == 1:
        return f(vals[0])
    return f"{f(np.mean(vals))} ± {f(np.std(vals))}"


def table(ds, R):
    g = group(R)
    rows = [("Held-out typing, leaf top-1 (%)", ("test", "leaf_top1"), True),
            ("Held-out typing, leaf MRR", ("test", "leaf_MRR"), False),
            ("Held-out typing, leaf Hits@10 (%)", ("test", "leaf_hits10"), True)]
    if ds == "dbpedia":
        rows += [("Top class (9) top-1 (%)", ("test", "level1_top1"), True),
                 ("Mid class (70) top-1 (%)", ("test", "level2_top1"), True),
                 ("Hierarchy-consistent predictions (%)", ("test", "consistent"), True),
                 ("Unseen-class individuals, leaf top-1 (%)", ("unseen", "leaf_top1"), True),
                 ("Unseen-class individuals, top class (%)", ("unseen", "level1_top1"), True)]
    rows += [("Subsumption F1, individual is-a class (%)", ("subsumption", "F1"), True),
             ("Order: TBox child farther out than parent (%)", ("order_tbox",), True),
             ("Order: held-out individual farther out than its class (%)", ("test", "order_individuals"), True),
             ("Order: training individual farther out than its class (%)", ("order_train_individuals",), True),
             ("Depth: Spearman(level, distance from origin)", ("test", "depth_spearman"), False),
             ("10 nearest held-out individuals, same leaf class (%)", ("test", "nn10_same_leaf"), True),
             ("10 nearest held-out individuals, same top branch (%)", ("test", "nn10_same_top"), True),
             ("Graph from distances, MAP: TBox + training individuals", ("seen_graph_MAP",), False),
             ("Graph from distances, MAP: TBox + held-out individuals", ("test", "heldout_graph_MAP"), False),
             ("Spearman(shortest path, distance): held-out graph", ("test", "heldout_graph_path_spearman"), False)]
    fams = [f for f in ORDER if f in g]
    out = ["| Check | " + " | ".join(NAMES[f] + (f" (n={len(g[f])})" if len(g[f]) > 1 else "") for f in fams) + " |",
           "|---|" + "---|" * len(fams)]
    for lab, path, pct in rows:
        out.append(f"| {lab} | " + " | ".join(cell(g[f], path, pct) for f in fams) + " |")
    t = R.get("kont_s0", {}).get("test", {})
    out.append(f"\nChance for the neighbour check: same leaf {100 * t.get('chance_same_leaf', 0):.1f}%, same top branch "
               f"{100 * t.get('chance_same_top', 0):.1f}%. Single runs show [95% bootstrap interval]; several seeds show mean ± sd.")
    if "paired_leaf_top1" in R:
        out.append("\nPaired bootstrap, K-Ont seed 0 minus each model, held-out leaf top-1 (percentage points, 95% interval):\n")
        for k, (m, lo, hi) in R["paired_leaf_top1"].items():
            out.append(f"- {k}: {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    return "\n".join(out)


def figure(all_R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    KC, GREY, INK, MUTED = "#A4123F", "#A7AEB8", "#1F2937", "#4B5563"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#C9CED6", "xtick.color": MUTED, "ytick.color": INK})
    panels = [("Held-out typing, leaf top-1", ("test", "leaf_top1")),
              ("Held-out individual farther out than its class", ("test", "order_individuals")),
              ("10-NN same leaf class", ("test", "nn10_same_leaf"))]
    fig, axs = plt.subplots(len(all_R), len(panels), figsize=(11, 2.6 * len(all_R)), squeeze=False,
                            gridspec_kw={"wspace": 0.85, "hspace": 0.6})
    for i, (ds, R) in enumerate(all_R.items()):
        g = group(R)
        fams = [f for f in ORDER if f in g and f not in ("poinc", "murp", "roth")]
        for j, (title, path) in enumerate(panels):
            ax = axs[i][j]
            vals = []
            for f in fams:
                v = [get(r, path) for r in g[f]]
                v = [x[0] if isinstance(x, list) else x for x in v if x is not None]
                vals.append(100 * float(np.mean(v)) if v else 0)
            y = range(len(fams))[::-1]
            ax.barh(list(y), vals, color=[KC if f == "kont" else GREY for f in fams], height=0.6)
            for yy, v, f in zip(y, vals, fams):
                ax.text(v + 1.5, yy, f"{v:.1f}", va="center", fontsize=8.5, color=INK, fontweight="bold" if f == "kont" else "normal")
            ax.set_yticks(list(y), [NAMES[f] for f in fams])
            ax.set_xlim(0, 112)
            ax.tick_params(axis="y", length=0)
            ax.xaxis.grid(True, color="#ECEEF1", lw=0.7)
            ax.set_axisbelow(True)
            ax.set_title(f"{ds}: {title} (%)", fontsize=9.5, color=INK, loc="left")
    out = os.path.join(HERE, "docs", "diagrams", "report", "F6_hyperbolic_bench.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("wrote", out)


def main():
    all_R, md = {}, ["# Hyperbolic correctness benchmark (Step 79)\n"]
    for ds in ("dbpedia", "wordnet"):
        p = os.path.join(HERE, "data", ds, "hyper_eval.json")
        if os.path.exists(p):
            all_R[ds] = json.load(open(p))
            md += [f"## {ds}\n", table(ds, all_R[ds]), ""]
    open(os.path.join(HERE, "data", "hyper_bench_summary.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    figure(all_R)


if __name__ == "__main__":
    main()
