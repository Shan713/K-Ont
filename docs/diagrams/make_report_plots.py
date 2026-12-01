"""Result plots for the Phase-II external review report (numbers from docs/BUILD_LOG.md, Steps 41, 47, 48, 61, 69-70, 74).

    .venv-crystallm\\Scripts\\python docs\\diagrams\\make_report_plots.py  ->  docs/diagrams/report/F*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report")
KONT, BASE, MG, INK, MUTED = "#A4123F", "#A7AEB8", "#5B7DBF", "#1F2937", "#4B5563"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.5, "axes.edgecolor": "#C9CED6", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def hbar(ax, labels, vals, ours, title, xmax, fmt="{:.1f}"):
    y = range(len(labels))[::-1]
    cols = [KONT if o else BASE for o in ours]
    ax.barh(list(y), vals, color=cols, height=0.62)
    for yy, v, o in zip(y, vals, ours):
        ax.text(v + xmax * 0.012, yy, fmt.format(v), va="center", fontsize=9.5, color=INK, fontweight="bold" if o else "normal")
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, xmax)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)
    ax.xaxis.grid(True, color="#ECEEF1", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def f1():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.0), gridspec_kw={"wspace": 0.75})
    hbar(axs[0], ["CrystaLLM (fine-tuned on the KG)", "Composition-similarity rule", "Hautier substitution", "K-Ont templates"],
         [48.3, 51.3, 52.1, 60.5], [0, 0, 0, 1], "(a) Right structure at the first attempt (%), 902 held-out", 75)
    hbar(axs[1], ["CrystaLLM ×8 + CHGNet", "K-Ont templates + CHGNet", "K-Ont + CrystaLLM + CHGNet", "  … with K-Ont tie-break"],
         [63.7, 61.7, 69.3, 70.7], [0, 1, 1, 1], "(b) One committed answer (%), 300 held-out", 85)
    for ax in axs:
        ax.set_xlabel("% matching the known structure", fontsize=9, color=MUTED)
    fig.savefig(os.path.join(OUT, "F1_framework_selection.png"), dpi=300, bbox_inches="tight")


def f2():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.1), gridspec_kw={"wspace": 0.7, "width_ratios": [1.15, 1]})
    hbar(axs[0], ["Random framework", "K-Ont first pick", "K-Ont + CHGNet single point", "K-Ont + CHGNet, best of 3 relaxed", "Ceiling of the candidate pool"],
         [43.2, 51.7, 63.2, 68.0, 69.5], [0, 1, 1, 1, 0], "(a) Stable (≤ 0.1 eV/atom) after relaxation (%), 400 new formulas", 80)
    axs[0].set_xlabel("% within 0.1 eV/atom of the hull (CHGNet)", fontsize=9, color=MUTED)
    ax = axs[1]
    n = ["3", "4", "5", "6", "7"]
    k, m = [63.3, 73.0, 57.8, 38.0, 25.0], [45, 36, 27, 13, 3]
    x = range(len(n))
    ax.bar([i - 0.2 for i in x], k, 0.38, color=KONT, label="K-Ont templates (1,239 sampled)")
    ax.bar([i + 0.2 for i in x], m, 0.38, color=MG, label="OS-conditioned MatterGen (15,980)")
    for i in x:
        ax.text(i - 0.2, k[i] + 1.5, f"{k[i]:.0f}", ha="center", fontsize=8.5, color=INK)
        ax.text(i + 0.2, m[i] + 1.5, f"{m[i]:.0f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(list(x), n)
    ax.set_xlabel("elements in the formula", fontsize=9, color=MUTED)
    ax.set_ylabel("% ≤ 0.1 eV/atom", fontsize=9, color=MUTED)
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color="#ECEEF1", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("(b) Same 31 systems and hull reference", fontsize=10.5, color=INK, loc="left", pad=8)
    fig.savefig(os.path.join(OUT, "F2_generation_stability.png"), dpi=300, bbox_inches="tight")


def f4():
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    hbar(ax, ["Random framework", "K-Ont first pick", "K-Ont + CHGNet single point", "K-Ont + CHGNet, best of 3 relaxed", "Ceiling of the candidate pool"],
         [43.2, 51.7, 63.2, 68.0, 69.5], [0, 1, 1, 1, 0], "Stable (<= 0.1 eV/atom) after relaxation (%), 400 new formulas", 80)
    ax.set_xlabel("% within 0.1 eV/atom of the hull (CHGNet)", fontsize=9, color=MUTED)
    fig.savefig(os.path.join(OUT, "F4_selection.png"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    f1()
    f2()
    f4()
    print("wrote F1, F2 to", OUT)
