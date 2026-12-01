"""Step 71: does CrystaLLM-large widen the candidate pool for the 30k compositions?

Step 68 dropped CrystaLLM because the small KG-fine-tuned model passed the bond floors 2% of the time. Step 70 found
the pool, not the ranking, is the limit. Here the published large model (crystallm_v1_large, 200M parameters) writes
--samples CIFs for formulas of the Step 69 energy table, so each formula already has relaxed K-Ont candidates.

  gen     prompt = formula x Z (largest Z of 1, 2, 4 with <= 40 atoms; formulas over 48 atoms skipped), no space group;
          kept = parses, right composition, clears the real-oxide bond floors after <= 10% stretch, unique
  relax   CHGNet, same settings as the table (fmax 0.1, <= 300 steps)
  report  per source: yield; stable share (relaxed E_hull <= 0.1 eV/atom) of K-Ont's first pick, best of K-Ont's top 3,
          best CrystaLLM sample, and best of K-Ont's top 3 + CrystaLLM; paired energies

Fixed before the run: CrystaLLM-large goes back into the pipeline if, on the same formulas, best of (K-Ont top 3 +
CrystaLLM) has a stable share above best of K-Ont top 3 with the 95% interval of the difference clear of zero.

    .venv-crystallm/Scripts/python.exe -u abox/gen30k_large.py --stage gen
    .venv-crystallm/Scripts/python.exe -u abox/gen30k_large.py --stage relax
    .venv-crystallm/Scripts/python.exe abox/gen30k_large.py --stage report
"""
import argparse
import json
import os
import statistics
import sys
import time
import warnings

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "abox"))
warnings.filterwarnings("ignore")
from gen30k_audit import AUD, TABLE, TIE, boot, hull_fn  # noqa: E402

GEN, REL = os.path.join(AUD, "large_samples.json"), os.path.join(AUD, "large_relaxed.json")


def keys(a):
    res = json.load(open(TABLE))
    out = []
    for kind, n in (("T|", a.templates), ("M|", a.mixed)):
        out += [k for k, v in res.items() if k.startswith(kind) and v and sum("e1" in r for r in v) >= 3][:n]
    return out


def stage_gen(a):
    import torch
    from pymatgen.core import Composition, Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    import phaseC_generate as gen
    from gen30k_compositions import physical
    out = json.load(open(GEN)) if os.path.exists(GEN) else {}
    dev = "cuda"
    model, tok = gen.load_model(dev, "crystallm_v1_large"), gen.CIFTokenizer()
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    t0, todo = time.time(), [k for k in keys(a) if k not in out]
    for i, k in enumerate(todo):
        f = k.split("|")[-1]
        c = Composition(f)
        if c.num_atoms > 48:
            out[k] = {"skipped": "over 48 atoms", "samples": []}
            continue
        z = max([z for z in (1, 2, 4) if c.num_atoms * z <= 40] or [1])
        t1 = time.time()
        try:
            cifs = gen.sample_batch(model, tok, gen.prompt_for((c * z).formula.replace(" ", "")), a.samples, dev,
                                    max_new_tokens=1500)
        except RuntimeError as e:  # out of memory on a long cell
            torch.cuda.empty_cache()
            out[k] = {"skipped": str(e)[:60], "samples": []}
            continue
        rows, kept = [], []
        for cif in cifs:
            r = {"parsed": False, "right": False, "bond": False, "unique": False}
            try:
                s = Structure.from_str(gen.postprocess(cif), fmt="cif")
                r["parsed"] = True
                r["right"] = s.composition.reduced_formula == c.reduced_formula
                if r["right"]:
                    p, st = physical(s, max_stretch=1.10)
                    r["stretch"] = st
                    if p is not None:
                        r["bond"] = True
                        r["unique"] = not any(sm.fit(p, q) for q in kept)
                        if r["unique"]:
                            kept.append(p)
                            r["cif"], r["n"] = p.to(fmt="cif"), len(p)
            except Exception:
                pass
            rows.append(r)
        out[k] = {"z": z, "atoms": int(c.num_atoms * z), "sec": round(time.time() - t1, 1), "samples": rows}
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            json.dump(out, open(GEN, "w"))
            S = [r for v in out.values() for r in v["samples"]]
            print(f"gen {i + 1}/{len(todo)} ({(time.time() - t0) / 60:.0f} min) samples {len(S)} "
                  f"parsed {sum(r['parsed'] for r in S)} right {sum(r['right'] for r in S)} "
                  f"bond {sum(r['bond'] for r in S)} unique {sum(r['unique'] for r in S)}", flush=True)
    json.dump(out, open(GEN, "w"))
    print("done")


def stage_relax(a):
    import torch
    from chgnet.model import StructOptimizer
    from pymatgen.core import Structure
    G = json.load(open(GEN))
    out = json.load(open(REL)) if os.path.exists(REL) else {}
    opt = StructOptimizer(use_device="cuda" if torch.cuda.is_available() else "cpu")
    t0, todo = time.time(), [k for k in G if k not in out]
    for i, k in enumerate(todo):
        rows = []
        for j, r in enumerate(G[k]["samples"]):
            if not r.get("cif"):
                continue
            try:
                s = Structure.from_str(r["cif"], fmt="cif")
                x = opt.relax(s, fmax=0.1, steps=300, verbose=False)
                tr = x["trajectory"]
                rows.append({"sample": j, "n": len(s), "stretch": r["stretch"], "e0": float(tr.energies[0]) / len(s),
                             "e1": float(tr.energies[-1]) / len(s), "steps": len(tr.energies),
                             "dv": x["final_structure"].volume / s.volume - 1})
            except Exception as e:
                rows.append({"sample": j, "error": str(e)[:60]})
        out[k] = rows
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            json.dump(out, open(REL, "w"))
            print(f"relax {i + 1}/{len(todo)} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print("done")


def stage_report(a):
    T, G, R, eh, rep = json.load(open(TABLE)), json.load(open(GEN)), json.load(open(REL)), hull_fn(), {}

    def pct(v):
        return round(100 * statistics.mean(v), 1) if v else None
    for kind, name in (("T|", "templates"), ("M|", "mixed")):
        ks = [k for k in G if k.startswith(kind)]
        S = [r for k in ks for r in G[k]["samples"]]
        secs = [G[k]["sec"] for k in ks if "sec" in G[k]]
        r = {"formulas": len(ks), "skipped": sum("skipped" in G[k] for k in ks), "samples": len(S),
             "parsed_pct": pct([x["parsed"] for x in S]), "right_composition_pct": pct([x["right"] for x in S]),
             "bond_pass_pct": pct([x["bond"] for x in S]),
             "bond_pass_unstretched_pct": pct([x["bond"] and x.get("stretch") == 1.0 for x in S]),
             "kept_unique_pct": pct([x["unique"] for x in S]),
             "sec_per_sample": round(statistics.mean(secs) / a.samples, 1) if secs else None}
        ks = [k for k in ks if "skipped" not in G[k]]
        k1, k3, cl, un, d, dv, drop = [], [], [], [], [], [], []
        for k in ks:
            f = k.split("|")[-1]
            K = sorted((x for x in T[k] if "e1" in x and "kont" in x["tags"] and x.get("order") != "random"),
                       key=lambda x: x["kont_rank"])
            C = [x for x in R.get(k, []) if "e1" in x]
            if not K:
                continue
            e1, e3 = K[0]["e1"], min(x["e1"] for x in K[:3])
            ec = min((x["e1"] for x in C), default=None)
            k1.append(eh(f, e1) <= 0.1)
            k3.append(eh(f, e3) <= 0.1)
            cl.append(ec is not None and eh(f, ec) <= 0.1)
            un.append(eh(f, min(e3, ec) if ec is not None else e3) <= 0.1)
            if ec is not None:
                d.append(ec - e3)
            dv += [abs(x["dv"]) for x in C]
            drop += [x["e0"] - x["e1"] for x in C]
        w, l = sum(v < -TIE for v in d), sum(v > TIE for v in d)
        r.update({"compared_formulas": len(k1),
                  "formulas_with_a_kept_sample_pct": round(100 * len(d) / max(len(k1), 1), 1),
                  "stable_pct": {"kont_first": pct(k1), "kont_top3": pct(k3), "crystallm_best": pct(cl),
                                 "kont_top3_plus_crystallm": pct(un)},
                  "union_minus_kont_top3_pts": [round(pct(un) - pct(k3), 1), boot([100 * (x - y) for x, y in zip(un, k3)])],
                  "crystallm_best_vs_kont_top3": {"formulas": len(d), "crystallm_lower": w, "kont_lower": l,
                                                  "tie": len(d) - w - l,
                                                  "median_dE_meV": round(1000 * statistics.median(d), 1) if d else None},
                  "crystallm_median_relax_drop_meV": round(1000 * statistics.median(drop), 1) if drop else None,
                  "crystallm_median_abs_dV_pct": round(100 * statistics.median(dv), 1) if dv else None})
        rep[name] = r
    json.dump(rep, open(os.path.join(AUD, "large_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gen", "relax", "report"])
    ap.add_argument("--templates", type=int, default=120)
    ap.add_argument("--mixed", type=int, default=80)
    ap.add_argument("--samples", type=int, default=5)
    a = ap.parse_args()
    {"gen": stage_gen, "relax": stage_relax, "report": stage_report}[a.stage](a)
