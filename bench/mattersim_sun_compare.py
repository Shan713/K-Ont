"""K-Ont template set vs OS-conditioned MatterGen set, both relaxed with MatterSim and screened with the same
S.U.N. script (team HPC run, sun_summary.py, 2026-11-14; S = E_hull <= 0.1 eV/atom).

The per-system tables below are transcribed from the two sun_summary.py printouts; the script checks that they add
up to the printed totals, then writes the summary JSON and the report figure.

    .venv-crystallm\\Scripts\\python bench\\mattersim_sun_compare.py
    -> data/gen30k/mattersim_sun/summary.json, docs/diagrams/report/F5_mattersim_sun.png
"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "gen30k", "mattersim_sun")
FIG = os.path.join(HERE, "docs", "diagrams", "report")

# system: (n, stable, novel, SUN)
KONT = {"Li-Al-O": (50, 26, 36, 13), "Li-Ni-O": (166, 91, 120, 45), "Li-Fe-O": (168, 99, 124, 57), "Li-V-O": (279, 197, 222, 137),
        "Li-Mn-O": (310, 215, 204, 108), "Li-Al-Fe-Mn-Ni-O": (970, 599, 970, 598), "Li-Al-Fe-Mn-O": (970, 777, 970, 771),
        "Li-Al-Fe-Mn-Ni-V-O": (970, 245, 970, 245), "Li-Al-Fe-V-O": (970, 612, 970, 606), "Li-Al-Mn-Ni-O": (970, 696, 970, 692),
        "Li-Al-Mn-O": (970, 690, 963, 643), "Li-Al-Mn-Ni-V-O": (970, 288, 970, 287), "Li-Al-Fe-Ni-O": (970, 576, 970, 576),
        "Li-Al-Fe-Ni-V-O": (970, 241, 970, 241), "Li-Al-Fe-O": (970, 746, 955, 691), "Li-Al-Fe-Mn-V-O": (970, 499, 970, 493),
        "Li-Al-V-O": (970, 637, 958, 606), "Li-Al-Ni-V-O": (970, 304, 970, 303), "Li-Al-Ni-O": (970, 697, 938, 649),
        "Li-Al-Mn-V-O": (970, 568, 970, 559), "Li-Fe-Mn-V-O": (970, 524, 970, 514), "Li-Fe-Mn-Ni-O": (970, 783, 970, 782),
        "Li-Fe-Mn-O": (970, 826, 930, 777), "Li-Fe-Mn-Ni-V-O": (970, 234, 970, 232), "Li-Fe-V-O": (970, 618, 921, 568),
        "Li-Fe-Ni-V-O": (970, 207, 970, 207), "Li-Fe-Ni-O": (970, 778, 946, 746), "Li-Mn-Ni-O": (970, 751, 932, 701),
        "Li-Mn-V-O": (970, 642, 947, 608), "Li-Mn-Ni-V-O": (970, 258, 970, 254), "Li-Ni-V-O": (970, 320, 948, 304)}
MG = {"Li-Al-Fe-Mn-Ni-O": (1024, 316, 981, 115), "Li-Al-Fe-Mn-Ni-V-O": (1024, 238, 975, 88), "Li-Al-Fe-Mn-O": (1024, 515, 955, 150),
      "Li-Al-Fe-Mn-V-O": (1024, 341, 990, 99), "Li-Al-Fe-Ni-O": (1024, 345, 974, 123), "Li-Al-Fe-Ni-V-O": (1024, 244, 994, 70),
      "Li-Al-Fe-O": (1024, 545, 878, 161), "Li-Al-Fe-V-O": (1024, 414, 953, 104), "Li-Al-Mn-Ni-O": (1024, 462, 913, 130),
      "Li-Al-Mn-Ni-V-O": (1024, 244, 970, 57), "Li-Al-Mn-O": (1024, 564, 877, 145), "Li-Al-Mn-V-O": (1024, 413, 930, 96),
      "Li-Al-Ni-O": (1024, 517, 815, 124), "Li-Al-Ni-V-O": (1024, 325, 878, 52), "Li-Al-O": (1024, 344, 811, 101),
      "Li-Al-V-O": (1024, 518, 743, 99), "Li-Fe-Mn-Ni-O": (1024, 573, 911, 176), "Li-Fe-Mn-Ni-V-O": (1024, 312, 986, 74),
      "Li-Fe-Mn-O": (1024, 771, 664, 204), "Li-Fe-Mn-V-O": (1024, 540, 912, 135), "Li-Fe-Ni-O": (1024, 620, 732, 168),
      "Li-Fe-Ni-V-O": (1024, 293, 906, 38), "Li-Fe-O": (1024, 646, 712, 207), "Li-Fe-V-O": (1024, 621, 709, 134),
      "Li-Mn-Ni-O": (1024, 702, 706, 169), "Li-Mn-Ni-V-O": (1024, 372, 889, 45), "Li-Mn-O": (1024, 714, 579, 202),
      "Li-Mn-V-O": (1024, 693, 741, 157), "Li-Ni-O": (1024, 630, 582, 128), "Li-Ni-V-O": (1024, 377, 784, 44),
      "Li-V-O": (1024, 661, 637, 185)}
# printed totals (ALL row) and the extra columns
TOT = {"K-Ont templates": {"n": 26193, "stable": 14744, "novel": 25664, "SUN": 14013, "stable_le_0": 11, "SUN_le_0": 10,
                           "stable_and_novel": 14266, "bvs_ok": 25433, "Li_and_O": 26193, "all_target_elements": 26193,
                           "distinct_formulas_LiO": 10675},
       "OS-conditioned MatterGen": {"n": 31744, "stable": 14870, "novel": 26087, "SUN": 3780, "stable_le_0": 204, "SUN_le_0": 145,
                                    "stable_and_novel": 9731, "bvs_ok": 25395, "Li_and_O": 27673, "all_target_elements": 18627,
                                    "distinct_formulas_LiO": 3933}}
KONT_SOURCE = {"one-to-one templates": (4595, 1824, 1440), "host-based (mixed-site)": (21375, 12736, 12514), "host substitution": (223, 184, 59)}


def nel(system):
    return len(system.split("-"))


def by_elements(tab):
    out = {}
    for s, (n, st, nov, sun) in tab.items():
        k = nel(s)
        a = out.setdefault(k, [0, 0, 0])
        a[0] += n
        a[1] += st
        a[2] += sun
    return {k: {"n": v[0], "stable_pct": round(100 * v[1] / v[0], 1), "SUN_pct": round(100 * v[2] / v[0], 1)} for k, v in sorted(out.items())}


def main():
    for name, tab in (("K-Ont templates", KONT), ("OS-conditioned MatterGen", MG)):
        assert len(tab) == 31
        t = TOT[name]
        for i, key in ((0, "n"), (1, "stable"), (2, "novel"), (3, "SUN")):
            s = sum(v[i] for v in tab.values())
            assert s == t[key], (name, key, s, t[key])
    rep = {}
    for name, tab in (("K-Ont templates", KONT), ("OS-conditioned MatterGen", MG)):
        t = TOT[name]
        n = t["n"]
        rep[name] = {"n": n, **{k + "_pct": round(100 * t[k] / n, 2) for k in ("Li_and_O", "all_target_elements", "bvs_ok", "stable", "novel", "SUN", "stable_le_0", "SUN_le_0")},
                     "unique_among_stable_novel_pct": round(100 * t["SUN"] / t["stable_and_novel"], 1),
                     "SUN": t["SUN"], "SUN_le_0": t["SUN_le_0"], "stable_le_0": t["stable_le_0"],
                     "per_10k_on_or_below_hull": round(1e4 * t["stable_le_0"] / n, 1),
                     "distinct_formulas_LiO": t["distinct_formulas_LiO"], "by_elements": by_elements(tab)}
    rep["K-Ont templates"]["by_source_SUN_pct"] = {k: round(100 * v[2] / v[0], 1) for k, v in KONT_SOURCE.items()}
    rep["note"] = ("Both sets relaxed with MatterSim and screened by the same sun_summary.py (team HPC, 2026-11-14). "
                   "S = E_hull <= 0.1 eV/atom; stable_le_0 = at or below the reference hull.")
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    figure(rep)


def figure(rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    KC, MC, INK, MUTED = "#A4123F", "#5B7DBF", "#1F2937", "#4B5563"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.5, "axes.edgecolor": "#C9CED6", "xtick.color": MUTED,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    k, m = rep["K-Ont templates"], rep["OS-conditioned MatterGen"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"wspace": 0.3, "width_ratios": [1.15, 1.1]})

    ax = axs[0]
    lab = ["On target", "Stable", "Novel", "S.U.N."]
    kv = [k["all_target_elements_pct"], k["stable_pct"], k["novel_pct"], k["SUN_pct"]]
    mv = [m["all_target_elements_pct"], m["stable_pct"], m["novel_pct"], m["SUN_pct"]]
    x = range(len(lab))
    ax.bar([i - 0.2 for i in x], kv, 0.38, color=KC, label="K-Ont templates (26,193)")
    ax.bar([i + 0.2 for i in x], mv, 0.38, color=MC, label="OS-conditioned MatterGen (31,744)")
    for i in x:
        ax.text(i - 0.2, kv[i] + 1.5, f"{kv[i]:.1f}", ha="center", fontsize=8, color=INK)
        ax.text(i + 0.2, mv[i] + 1.5, f"{mv[i]:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x), lab, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of generated structures", fontsize=9, color=MUTED)
    ax.yaxis.grid(True, color="#ECEEF1", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("(a) Screening metrics (MatterSim)", fontsize=10.5, color=INK, loc="left", pad=8)

    ax = axs[1]
    ne = [3, 4, 5, 6, 7]
    kv = [k["by_elements"][e]["SUN_pct"] for e in ne]
    mv = [m["by_elements"][e]["SUN_pct"] for e in ne]
    x = range(len(ne))
    ax.bar([i - 0.2 for i in x], kv, 0.38, color=KC)
    ax.bar([i + 0.2 for i in x], mv, 0.38, color=MC)
    for i in x:
        ax.text(i - 0.2, kv[i] + 1.2, f"{kv[i]:.0f}", ha="center", fontsize=8, color=INK)
        ax.text(i + 0.2, mv[i] + 1.2, f"{mv[i]:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x), [str(e) for e in ne])
    ax.set_xlabel("elements in the chemical system", fontsize=9, color=MUTED)
    ax.set_ylabel("S.U.N. rate (%)", fontsize=9, color=MUTED)
    ax.set_ylim(0, 75)
    ax.yaxis.grid(True, color="#ECEEF1", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("(b) S.U.N. rate by system size", fontsize=10.5, color=INK, loc="left", pad=8)

    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(os.path.join(FIG, "F5_mattersim_sun.png"), dpi=300, bbox_inches="tight")
    print("wrote", os.path.join(FIG, "F5_mattersim_sun.png"))


if __name__ == "__main__":
    main()
