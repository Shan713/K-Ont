"""Step 74: K-Ont template generation vs oxidation-state-conditioned MatterGen on the same 31 Li-oxide systems.

MatterGen numbers come from the team's paper draft (main_v2.pdf, summary statistics only; no per-structure data). This
script measures the same quantities on the K-Ont release (data/gen30k/release) as closely as our tools allow:

  sample   40 released CIFs per system, uniformly at random (seed 0), plus every released CIF of the formulas that
           also appear in MatterGen's ten ranked candidates (draft Table 5)
  relax    CHGNet (fmax 0.1 eV/A, <= 300 steps); E above hull vs 2,566 MP GGA/GGA+U entries     (GPU)
  bvs      pymatgen BVAnalyzer on the released (unrelaxed) and relaxed structures: assignable / single / mixed
           valence, as in draft Section 3.2                                                      (CPU)
  report   K-Ont vs MatterGen side by side, with Wilson 95% intervals for proportions and bootstrap intervals for medians

Not identical to the draft: CHGNet instead of MatterSim, and an MP-only hull instead of MatterGen's Alex-MP-20 hull
(an MP-only hull has fewer competing phases, which lowers E_hull; this favours K-Ont). Stated in every output.

    .venv-crystallm/Scripts/python.exe bench/compare_mattergen.py --stage sample
    .venv-crystallm/Scripts/python.exe -u bench/compare_mattergen.py --stage relax
    .venv-crystallm/Scripts/python.exe bench/compare_mattergen.py --stage bvs
    .venv-crystallm/Scripts/python.exe bench/compare_mattergen.py --stage report
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time
import warnings

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "abox"))
warnings.filterwarnings("ignore")
REL = os.path.join(HERE, "data", "gen30k", "release")
OUT = os.path.join(HERE, "data", "gen30k", "compare_mattergen")
SAMPLE, RELAX, BVS = (os.path.join(OUT, f) for f in ("sample.json", "relaxed.json", "bvs.json"))
TOP10 = {"Li4AlFe3(NiO5)2": 0.011, "Li2Fe2NiO5": 0.017, "Li3MnAlNiO6": 0.009, "Li4MnFe2Ni3O10": 0.024, "Li3AlFe2(NiO4)2": 0.020,
         "Li3Fe3(NiO4)2": -0.005, "Li3MnFeNiO6": -0.004, "Li4MnV2O8": 0.023, "Li4MnFe4NiO10": 0.027, "Li4Mn2AlFe3O10": 0.030}

# MatterGen (OS-conditioned), from the draft
MG = {"structures": 15980, "pairs": 799,
      "ehull_median": 0.129, "ehull_mean": 0.138, "ehull_q1": 0.095, "ehull_q3": 0.166,
      "le_0.05": 674, "le_0.1": 4537,
      "le_0.1_by_n": {"3": 45, "4": 36, "5": 27, "6": 13, "7": 3},
      "median_by_n": {"3": 0.107, "4": 0.120, "5": 0.128, "6": 0.143, "7": 0.156},
      "best_of_k_le_0.1": {"1": 28.4, "5": 49.6, "10": 56.9, "20": 61.8},
      "initial": {"n": 31744, "assignable": 25175, "single": 20002, "mixed": 5173},
      "conditioned_single_valence_any": None, "os_match_after_relax": 9717,
      "novel_of_stable": [3009, 3256], "sun": 362, "dft_le_0.03": 122, "dft_evaluated": 361}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def boot_median(v, n=4000, seed=0):
    rng = random.Random(seed)
    m = sorted(statistics.median(rng.choices(v, k=len(v))) for _ in range(n))
    return [round(m[int(0.025 * n)], 3), round(m[int(0.975 * n) - 1], 3)]


def stage_sample(a):
    from pymatgen.core import Composition
    rows = list(csv.DictReader(open(os.path.join(REL, "manifest.csv"), encoding="utf-8")))
    rng = random.Random(0)
    by_sys = {}
    for r in rows:
        by_sys.setdefault(r["system"], []).append(r)
    pick = []
    for s, rs in sorted(by_sys.items()):
        pick += [dict(r, why="random") for r in rng.sample(rs, min(a.per_system, len(rs)))]
    top = {Composition(f).reduced_formula: f for f in TOP10}
    have = {r["id"] for r in pick}
    for r in rows:
        rf = Composition(r["formula"]).reduced_formula
        if rf in top:
            if r["id"] in have:
                next(p for p in pick if p["id"] == r["id"])["top10"] = top[rf]
            else:
                pick.append(dict(r, why="top10", top10=top[rf]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(pick, open(SAMPLE, "w"), indent=0)
    print(len(pick), "structures:", sum(p["why"] == "random" for p in pick), "random,", sum(p["why"] == "top10" for p in pick), "extra for overlapping formulas")


def stage_relax(a):
    import torch
    from chgnet.model import StructOptimizer
    from pymatgen.core import Structure
    from gen30k_audit import hull_fn
    eh = hull_fn()
    S = json.load(open(SAMPLE))
    out = json.load(open(RELAX)) if os.path.exists(RELAX) else {}
    opt = StructOptimizer(use_device="cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    todo = [p for p in S if p["id"] not in out]
    for i, p in enumerate(todo):
        s = Structure.from_file(os.path.join(REL, p["path"]))
        try:
            r = opt.relax(s, fmax=0.1, steps=300, verbose=False)
            tr = r["trajectory"]
            e1 = float(tr.energies[-1]) / len(s)
            out[p["id"]] = {"e0": float(tr.energies[0]) / len(s), "e1": e1, "ehull": eh(p["formula"], e1), "steps": len(tr.energies),
                            "dv": r["final_structure"].volume / s.volume - 1, "cif": r["final_structure"].to(fmt="cif")}
        except Exception as e:
            out[p["id"]] = {"error": str(e)[:80]}
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            json.dump(out, open(RELAX, "w"))
            print(f"relax {i + 1}/{len(todo)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print("done")


def classify(s):
    from pymatgen.analysis.bond_valence import BVAnalyzer
    try:
        v = BVAnalyzer().get_valences(s)
    except Exception:
        return "not assignable", None
    st = {}
    for site, x in zip(s, v):
        st.setdefault(site.specie.symbol, set()).add(x)
    return ("mixed" if any(len(x) > 1 for x in st.values()) else "single"), {k: sorted(x) for k, x in st.items()}


def stage_bvs(a):
    from pymatgen.core import Structure
    S, R = json.load(open(SAMPLE)), json.load(open(RELAX))
    out = {}
    for i, p in enumerate(S):
        s0 = Structure.from_file(os.path.join(REL, p["path"]))
        c0, st0 = classify(s0)
        rec = {"released": c0, "states": st0}
        if "cif" in R.get(p["id"], {}):
            c1, st1 = classify(Structure.from_str(R[p["id"]]["cif"], fmt="cif"))
            rec.update(relaxed=c1, states_relaxed=st1)
        out[p["id"]] = rec
    json.dump(out, open(BVS, "w"), indent=0)
    print("done", len(out))


def stage_report(a):
    from pymatgen.core import Composition
    S, R, V = json.load(open(SAMPLE)), json.load(open(RELAX)), json.load(open(BVS))
    rnd = [p for p in S if p["why"] == "random" and "ehull" in R.get(p["id"], {})]
    sys.path.insert(0, os.path.join(HERE, "bench"))
    from mattergen_reference import hull_fn_mg
    hmg = hull_fn_mg()
    for p in rnd:
        R[p["id"]]["ehull_mp"] = R[p["id"]]["ehull"]
        R[p["id"]]["ehull"] = hmg(p["formula"], R[p["id"]]["e1"])
    eh_mp = [R[p["id"]]["ehull_mp"] for p in rnd]
    eh = [R[p["id"]]["ehull"] for p in rnd]
    n = len(eh)
    k05, k10 = sum(x <= 0.05 for x in eh), sum(x <= 0.1 for x in eh)
    q = statistics.quantiles(eh, n=4)
    rep = {"caveats": ["K-Ont: CHGNet relaxation; E_hull on MatterGen's own reference hull (Alex-MP-20, MP2020 correction, 3,398 Li-TM-O entries), the same hull as the draft. MatterGen: MatterSim relaxation.",
                       "Remaining difference: CHGNet vs MatterSim energies. MP-only hull values are given for reference (ehull_mp_only).",
                       "MatterGen counts are taken from the draft; no per-structure data, so no paired test is possible.",
                       "K-Ont sample: 40 per system, so systems are equally weighted; MatterGen's 15,980 are weighted by its 799 pairs."],
           "kont_sample": n}
    rep["ehull"] = {"kont": {"median": round(statistics.median(eh), 3), "median_ci95": boot_median(eh), "mean": round(statistics.mean(eh), 3),
                             "q1": round(q[0], 3), "q3": round(q[2], 3), "le_0.05": [k05, n, round(100 * k05 / n, 1), wilson(k05, n)],
                             "le_0.1": [k10, n, round(100 * k10 / n, 1), wilson(k10, n)]},
                    "mattergen": {"median": MG["ehull_median"], "mean": MG["ehull_mean"], "q1": MG["ehull_q1"], "q3": MG["ehull_q3"],
                                  "le_0.05": [MG["le_0.05"], MG["structures"], round(100 * MG["le_0.05"] / MG["structures"], 1), wilson(MG["le_0.05"], MG["structures"])],
                                  "le_0.1": [MG["le_0.1"], MG["structures"], round(100 * MG["le_0.1"] / MG["structures"], 1), wilson(MG["le_0.1"], MG["structures"])]}}
    # two-proportion z-test (K-Ont sample vs MatterGen counts)
    def ztest(k1, n1, k2, n2):
        p = (k1 + k2) / (n1 + n2)
        z = (k1 / n1 - k2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
        return round(z, 2), float(f"{math.erfc(abs(z) / math.sqrt(2)):.2g}")
    rep["ehull_mp_only"] = {"median": round(statistics.median(eh_mp), 3), "le_0.1_pct": round(100 * sum(x <= 0.1 for x in eh_mp) / n, 1),
                            "mean_shift_vs_mattergen_hull_meV": round(1000 * statistics.mean(x - y for x, y in zip(eh, eh_mp)), 1)}
    rep["ehull"]["le_0.1_diff_pts"] = round(100 * (k10 / n - MG["le_0.1"] / MG["structures"]), 1)
    rep["ehull"]["le_0.1_z_p"] = ztest(k10, n, MG["le_0.1"], MG["structures"])
    by = {}
    for p in rnd:
        by.setdefault(p["n_elements"], []).append(R[p["id"]]["ehull"])
    rep["by_n_elements"] = {k: {"n": len(v), "kont_median": round(statistics.median(v), 3), "mattergen_median": MG["median_by_n"][k],
                                "kont_le_0.1_pct": round(100 * sum(x <= 0.1 for x in v) / len(v), 1), "kont_ci95": wilson(sum(x <= 0.1 for x in v), len(v)),
                                "mattergen_le_0.1_pct": MG["le_0.1_by_n"][k]} for k, v in sorted(by.items())}
    by_src = {}
    for p in rnd:
        by_src.setdefault(p["source"], []).append(R[p["id"]]["ehull"])
    rep["by_source"] = {k: {"n": len(v), "median": round(statistics.median(v), 3), "le_0.1_pct": round(100 * sum(x <= 0.1 for x in v) / len(v), 1)}
                        for k, v in by_src.items()}
    rep["relaxation"] = {"median_drop_meV": round(1000 * statistics.median(R[p["id"]]["e0"] - R[p["id"]]["e1"] for p in rnd), 1),
                         "median_abs_dV_pct": round(100 * statistics.median(abs(R[p["id"]]["dv"]) for p in rnd), 1)}
    # BVS
    rel = [p for p in S if p["why"] == "random"]
    for stage in ("released", "relaxed"):
        c = [V[p["id"]].get(stage) for p in rel if V[p["id"]].get(stage)]
        m = len(c)
        rep.setdefault("bvs", {})[stage] = {k: [c.count(k), m, round(100 * c.count(k) / m, 1), wilson(c.count(k), m)] for k in ("single", "mixed", "not assignable")}
    I = MG["initial"]
    rep["bvs"]["mattergen_initial"] = {"single": [I["single"], I["n"], round(100 * I["single"] / I["n"], 1)], "mixed": [I["mixed"], I["n"], round(100 * I["mixed"] / I["n"], 1)],
                                       "not assignable": [I["n"] - I["assignable"], I["n"], round(100 * (I["n"] - I["assignable"]) / I["n"], 1)]}
    rep["bvs"]["mattergen_conditioned_match_after_relax"] = [MG["os_match_after_relax"], MG["structures"], round(100 * MG["os_match_after_relax"] / MG["structures"], 1)]
    # novelty vs MatterGen's reference set (Alex-MP-20), StructureMatcher on the relaxed structure, as in the draft
    from mattergen_reference import novel_mg
    from pymatgen.core import Structure
    isnovel = novel_mg()
    nov = {}
    for p in rnd:
        nv, nref = isnovel(Structure.from_str(R[p["id"]]["cif"], fmt="cif"))
        nov[p["id"]] = (nv, nref, p["formula_in_materials_project"] == "True")
    st = [p for p in rnd if R[p["id"]]["ehull"] <= 0.1]
    k_all, k_st = sum(nov[p["id"]][0] for p in rnd), sum(nov[p["id"]][0] for p in st)
    mg_n, mg_s = MG["novel_of_stable"]
    rep["novelty"] = {"kont_all": [k_all, n, round(100 * k_all / n, 1), wilson(k_all, n)],
                      "kont_of_stable": [k_st, len(st), round(100 * k_st / max(len(st), 1), 1), wilson(k_st, len(st))],
                      "mattergen_of_stable": [mg_n, mg_s, round(100 * mg_n / mg_s, 1), wilson(mg_n, mg_s)],
                      "kont_formula_has_reference_entries": sum(nov[p["id"]][1] > 0 for p in rnd),
                      "kont_formula_in_mp": sum(nov[p["id"]][2] for p in rnd),
                      "kont_matched_known_structure": n - k_all,
                      "method": "relaxed structure vs every Alex-MP-20 entry with the same reduced formula, pymatgen StructureMatcher defaults"}
    # S.U.N. per generated structure in the sample (stable + novel; unique = one per formula)
    sun = {}
    for p in st:
        if nov[p["id"]][0]:
            if p["formula"] not in sun or R[p["id"]]["e1"] < R[sun[p["formula"]]]["e1"]:
                sun[p["formula"]] = p["id"]
    rep["sun"] = {"kont_stable_and_novel": [sum(nov[p["id"]][0] for p in st), n, round(100 * sum(nov[p["id"]][0] for p in st) / n, 1)],
                  "kont_unique_formulas": len(sun),
                  "mattergen_stable_and_novel_per_structure": [mg_n, MG["structures"], round(100 * mg_n / MG["structures"], 1)],
                  "mattergen_sun_per_structure": [MG["sun"], MG["structures"], round(100 * MG["sun"] / MG["structures"], 1)],
                  "note": "MatterGen's stable count also requires a matching target oxidation state; K-Ont has no target."}
    # overlapping formulas
    ov = {}
    for p in S:
        if p.get("top10") and "ehull" in R.get(p["id"], {}):
            ov.setdefault(p["top10"], []).append((R[p["id"]]["ehull"], p["source"], p["id"], V[p["id"]].get("relaxed")))
    rep["overlap_top10"] = {f: {"mattergen_dft_ehull": TOP10[f], "kont_structures": len(v), "kont_best_chgnet_ehull": round(min(v)[0], 3),
                                "kont_best_source": min(v)[1], "kont_best_id": min(v)[2], "kont_le_0.1": sum(x[0] <= 0.1 for x in v)} for f, v in ov.items()}
    rep["scale"] = {"kont": {"structures": 26193, "formulas": 10675, "frameworks": 1089, "systems_at_quota": "26 of 26 multi-metal (970 each)"},
                    "mattergen": {"initial": 31744, "conditioned": 15980, "pairs": 799, "formulas": 782}}
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sample", "relax", "bvs", "report"])
    ap.add_argument("--per-system", type=int, default=40)
    a = ap.parse_args()
    {"sample": stage_sample, "relax": stage_relax, "bvs": stage_bvs, "report": stage_report}[a.stage](a)
