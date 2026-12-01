"""Preview figure: OnT (its own loss) vs K-Ont (same graph, same data), radially zoomed Poincare maps.
Both models trained on the small split graph (data/battgpt_merged_split_full; 486 steps); the only difference is
the in-batch negatives term. Inputs: data/hyperbolic_preview/{split_base,split_inbatch} from abox/hyperbolic_proof.py.

    .venv-crystallm\Scripts\python abox/hyperbolic_ont_vs_kont.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "abox"))
from hyperbolic_plots import disk  # noqa: E402

P = os.path.join(HERE, "data", "hyperbolic_preview")


def load(r):
    z = np.load(os.path.join(P, r, "map2d.npz"))
    m = {k[len("kont_"):]: z[k] for k in z.files if k.startswith("kont_")}
    return m, json.load(open(os.path.join(P, r, "map_labels.json"), encoding="utf-8")), json.load(open(os.path.join(P, r, "report.json"), encoding="utf-8"))


(mb, lb, rb), (mk, lk, rk) = load("split_base"), load("split_inbatch")
fig, axs = plt.subplots(1, 2, figsize=(13, 6.8))
disk(axs[0], mb, lb, "OnT (OnT's own loss)", rb["curvature"], True)
disk(axs[1], mk, lk, "K-Ont (+ in-batch negatives)", rk["curvature"], True)
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, fontsize=7, markerscale=2.5, frameon=False)
fig.text(0.5, 0.075, "Both trained on the same battery graph and data, same steps; only the in-batch negatives term differs. Radius = hyperbolic distance "
         "from the origin (10 centre to 20 rim); angles fitted to the pairwise distances.\nDiamonds: ontology classes joined by their subclass axioms.",
         ha="center", fontsize=7.5, color="#4a5160")
fig.subplots_adjust(bottom=0.14, top=0.94, wspace=0.02)
fig.savefig(os.path.join(P, "fig_ont_vs_kont.png"), dpi=220)
for n, r in (("OnT", rb), ("K-Ont", rk)):
    k = r["kont"]
    print(n, {x: k[x] for x in ("order_tbox_child_farther", "order_individual_farther_than_type", "typing_heldout_top1", "graph_faithfulness", "neighbours_heldout") if x in k})
