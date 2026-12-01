"""Step 75: screen the K-Ont release and build the DFT shortlist (the same funnel as the MatterGen pipeline).

Candidates: released structures whose formula is not in Materials Project (novel by formula) and has redox capacity
(some transition metal below its highest state: Mn 4+, Fe 3+, Ni 4+, V 5+), so it can deliver charge as a cathode.

  sp        CHGNet single-point energy per atom e0 for every candidate structure                 (GPU, ~1 h)
  relax     per formula, relax the structure with the lowest e0 (fmax 0.1 eV/A, <= 300 steps)     (GPU, ~7 h)
  relax2    per formula whose best E_hull is <= 0.2 eV/atom, also relax the next two by e0         (GPU)
  select    E_hull vs the MP hull (2,566 GGA/GGA+U entries); stable <= 0.1 eV/atom; BVS oxidation states on the
            relaxed structure (single / mixed / not assignable); one structure per formula (lowest e1)
            -> shortlist.csv (all S.U.N.), dft_set.csv (the set sent to DFT)
  Resumable: every stage writes its JSON every 50 structures.

    .venv-crystallm/Scripts/python.exe -u bench/screen_release.py --stage sp
    .venv-crystallm/Scripts/python.exe -u bench/screen_release.py --stage relax
    .venv-crystallm/Scripts/python.exe -u bench/screen_release.py --stage relax2
    .venv-crystallm/Scripts/python.exe bench/screen_release.py --stage select [--dft-random 150 --dft-top 50]
"""
import argparse
import csv
import json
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
OUT = os.path.join(HERE, "data", "gen30k", "screen")
SP, RX = os.path.join(OUT, "single_point.json"), os.path.join(OUT, "relaxed.json")
MAXOS = {"Mn": 4, "Fe": 3, "Ni": 4, "V": 5}
TOP10 = ["Li2Fe2NiO5", "Li3MnAlNiO6", "Li3AlFe2(NiO4)2", "Li3Fe3(NiO4)2", "Li3MnFeNiO6", "Li4MnV2O8"]


def candidates():
    from pymatgen.core import Composition
    rows = list(csv.DictReader(open(os.path.join(REL, "manifest.csv"), encoding="utf-8")))
    out = []
    for r in rows:
        c = Composition(r["formula"])
        room = sum(c[e] * m for e, m in MAXOS.items() if e in c) - (2 * c["O"] - c["Li"] - 3 * c.get("Al", 0))
        if r["formula_in_materials_project"] != "True" and room > 1e-6:
            out.append(dict(r, redox_room=round(room, 3)))
    return out


def save(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def stage_sp(a):
    import torch
    from chgnet.model import CHGNet
    from pymatgen.core import Structure
    os.makedirs(OUT, exist_ok=True)
    C = candidates()
    out = json.load(open(SP)) if os.path.exists(SP) else {}
    m = CHGNet.load(use_device="cuda" if torch.cuda.is_available() else "cpu")
    todo = [r for r in C if out.get(r["id"]) is None]   # also retries earlier failures
    t0 = time.time()
    for i in range(0, len(todo), 32):
        batch = todo[i:i + 32]
        ss = [Structure.from_file(os.path.join(REL, r["path"])) for r in batch]
        try:
            pr = m.predict_structure(ss, task="e", batch_size=4)
            es = [float(p["e"]) for p in pr]
        except Exception:
            torch.cuda.empty_cache()   # an out-of-memory error leaves the allocator full; free it before retrying
            es = []
            for s in ss:
                try:
                    es.append(float(m.predict_structure(s, task="e")["e"]))
                except Exception:
                    torch.cuda.empty_cache()
                    es.append(None)
        for r, e in zip(batch, es):
            out[r["id"]] = e
        if (i // 32) % 20 == 0:
            save(out, SP)
            print(f"sp {min(i + 32, len(todo))}/{len(todo)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    save(out, SP)
    print("done", len(out), "failed", sum(v is None for v in out.values()))


def relax_ids(ids, rows, label):
    import torch
    from chgnet.model import StructOptimizer
    from pymatgen.core import Structure
    sys.path.insert(0, os.path.join(HERE, "bench"))
    from mattergen_reference import hull_fn_mg
    eh = hull_fn_mg()   # MatterGen's own reference hull (Alex-MP-20), as in the draft
    out = json.load(open(RX)) if os.path.exists(RX) else {}
    opt = StructOptimizer(use_device="cuda" if torch.cuda.is_available() else "cpu")
    todo = [i for i in ids if i not in out]
    t0 = time.time()
    for n, i in enumerate(todo):
        r = rows[i]
        s = Structure.from_file(os.path.join(REL, r["path"]))
        try:
            x = opt.relax(s, fmax=0.1, steps=300, verbose=False)
            tr = x["trajectory"]
            e1 = float(tr.energies[-1]) / len(s)
            out[i] = {"e1": e1, "ehull": eh(r["formula"], e1), "steps": len(tr.energies), "dv": x["final_structure"].volume / s.volume - 1,
                      "cif": x["final_structure"].to(fmt="cif")}
        except Exception as e:
            out[i] = {"error": str(e)[:80]}
        if (n + 1) % 50 == 0 or n + 1 == len(todo):
            save(out, RX)
            print(f"{label} {n + 1}/{len(todo)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print("done")


def by_formula():
    C = candidates()
    sp = json.load(open(SP))
    rows = {r["id"]: r for r in C}
    F = {}
    for r in C:
        if sp.get(r["id"]) is not None:
            F.setdefault(r["formula"], []).append(r["id"])
    for f in F:
        F[f].sort(key=lambda i: sp[i])
    return F, rows


def stage_relax(a):
    F, rows = by_formula()
    order = sorted(F)
    random.Random(0).shuffle(order)          # random order: a partial run is an unbiased sample of all systems
    order.sort(key=lambda f: f not in TOP10)  # stable sort: shared formulas first, the rest stay shuffled
    relax_ids([F[f][0] for f in order], rows, "relax")


def stage_relax2(a):
    F, rows = by_formula()
    R = json.load(open(RX))
    ids = []
    for f, v in F.items():
        best = min((R[i]["ehull"] for i in v if "ehull" in R.get(i, {})), default=None)
        if best is not None and best <= a.near:
            ids += v[1:3]
    relax_ids(ids, rows, "relax2")


def stage_select(a):
    from pymatgen.analysis.bond_valence import BVAnalyzer
    from pymatgen.core import Structure
    F, rows = by_formula()
    R = json.load(open(RX))
    best = {}
    for f, v in F.items():
        done = [i for i in v if "ehull" in R.get(i, {})]
        if done:
            best[f] = min(done, key=lambda i: R[i]["e1"])
    sys.path.insert(0, os.path.join(HERE, "bench"))
    from mattergen_reference import novel_mg
    isnovel = novel_mg()
    sel, n_stable, n_not_novel = [], 0, 0
    for f, i in best.items():
        r, x = rows[i], R[i]
        if x["ehull"] > a.stable:
            continue
        n_stable += 1
        s = Structure.from_str(x["cif"], fmt="cif")
        nov, nref = isnovel(s)
        if not nov:
            n_not_novel += 1
            continue
        try:
            v = BVAnalyzer().get_valences(s)
            st = {}
            for site, q in zip(s, v):
                st.setdefault(site.specie.symbol, set()).add(q)
            bvs = "mixed" if any(len(q) > 1 for q in st.values()) else "single"
            states = " ".join(f"{e}{'/'.join(f'{q:+d}' for q in sorted(qs))}" for e, qs in sorted(st.items()))
        except Exception:
            bvs, states = "not assignable", ""
        sel.append({"id": i, "formula": f, "system": r["system"], "n_elements": r["n_elements"], "source": r["source"], "n_atoms": len(s),
                    "ehull_chgnet": round(x["ehull"], 4), "e1": round(x["e1"], 5), "dv": round(x["dv"], 4), "bvs": bvs, "states": states,
                    "redox_room": r["redox_room"], "kont_rank": r["kont_rank"], "template_or_host": r["template_id"] or r["host_id"],
                    "shared_with_mattergen_top10": f in TOP10})
    sel.sort(key=lambda z: z["ehull_chgnet"])
    keys = list(sel[0].keys()) if sel else []
    with open(os.path.join(OUT, "shortlist.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(sel)
    # DFT set: shared formulas + top by E_hull + an unbiased random sample (for a fair DFT-stable rate)
    ok = [z for z in sel if z["bvs"] != "not assignable" and z["n_atoms"] <= a.max_atoms]
    rng = random.Random(0)
    shared = [z for z in ok if z["shared_with_mattergen_top10"]]
    top = [z for z in ok if not z["shared_with_mattergen_top10"]][:a.dft_top]
    rest = [z for z in ok if z not in shared and z not in top]
    rnd = rng.sample(rest, min(a.dft_random, len(rest)))
    dft = [dict(z, dft_reason="shared") for z in shared] + [dict(z, dft_reason="top") for z in top] + [dict(z, dft_reason="random") for z in rnd]
    with open(os.path.join(OUT, "dft_set.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys + ["dft_reason"])
        w.writeheader()
        w.writerows(dft)
    eh = [R[i]["ehull"] for i in best.values()]
    summ = {"candidate_formulas": len(F), "candidate_structures": sum(len(v) for v in F.values()), "relaxed_formulas": len(best),
            "relaxations": sum("e1" in R[i] for i in R), "median_best_ehull": round(statistics.median(eh), 3),
            "stable_le_0.1": n_stable, "not_novel_vs_alex_mp20": n_not_novel, "sun": len(sel),
            "sun_le_0.05": sum(z["ehull_chgnet"] <= 0.05 for z in sel),
            "bvs": {k: sum(z["bvs"] == k for z in sel) for k in ("single", "mixed", "not assignable")},
            "dft_set": {"shared": len(shared), "top": len(top), "random": len(rnd), "total": len(dft)},
            "note": "S.U.N. = stable (CHGNet, MatterGen Alex-MP-20 hull, <= 0.1) + novel (formula not in MP; structure not matching any Alex-MP-20 entry of the same formula) + unique (one per formula)."}
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sp", "relax", "relax2", "select"])
    ap.add_argument("--near", type=float, default=0.2)
    ap.add_argument("--stable", type=float, default=0.1)
    ap.add_argument("--max-atoms", type=int, default=48)
    ap.add_argument("--dft-top", type=int, default=50)
    ap.add_argument("--dft-random", type=int, default=150)
    a = ap.parse_args()
    {"sp": stage_sp, "relax": stage_relax, "relax2": stage_relax2, "select": stage_select}[a.stage](a)
