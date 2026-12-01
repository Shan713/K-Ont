"""30k generation audit: what does K-Ont's ranking contribute, and a candidate energy table to fix it (Step 69).

The 30k set (Steps 63-68) uses K-Ont in two places: P2 ranks the template frameworks of a formula, P3 ranks the
single-metal hosts of a mixed-site formula. Neither use was tested on the 30k compositions themselves.

  hosts   (OnT venv) known multi-metal Li-M-O oxides from the Step 65 backtest: is K-Ont's top host one that
          rebuilds the real structure? Against a random host and the lowest-E_hull host.
          -> data/gen30k/audit/host_rank_backtest.json
  bonds   v1 templates (built before the bond floors, Step 66): bond-floor pass rate by K-Ont rank
          -> data/gen30k/audit/pass_by_rank.json
  fetch   (battGPT venv, MP key) Materials Project entries of Li-Al-Fe-Mn-Ni-V-O and every sub-system, for the hull
          -> data/gen30k/audit/mp_entries.json
  table   (GPU) candidate energy table on the 30k compositions. Per formula, several frameworks built exactly as the
          generators build them (bond floors included), each relaxed with CHGNet (fmax 0.1, 300 steps, cell free):
            templates: K-Ont's first 4 valid, the valid one with the lowest E_hull, 3 random valid others
                       (formulas with >= 6 candidates);
            mixed    : up to 6 hosts -- K-Ont's top 3, the lowest-E_hull host, random others -- Ewald-best valid
                       ordering on each, plus a random ordering on K-Ont's top host (formulas with >= 4 hosts).
          Resumable. -> data/gen30k/audit/energy_table.json
  report  same-formula energy comparisons from the table: K-Ont's first pick vs a random pick vs the lowest-E_hull
          pick vs the best of the candidates; Ewald vs random ordering; E above the MP hull if `fetch` has run.

    .venv/Scripts/python.exe           abox/gen30k_audit.py --stage hosts
    .venv-crystallm/Scripts/python.exe abox/gen30k_audit.py --stage bonds
    ../battGPT/.venv/Scripts/python.exe abox/gen30k_audit.py --stage fetch
    .venv-crystallm/Scripts/python.exe abox/gen30k_audit.py --stage table [--templates 400 --mixed 300]
    .venv-crystallm/Scripts/python.exe abox/gen30k_audit.py --stage report
"""
import argparse
import collections
import gzip
import json
import os
import random
import re
import statistics
import sys
import time
import warnings

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "abox"))
warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "data", "gen30k")
AUD = os.path.join(OUT, "audit")
DATA = os.path.join(HERE, "data", "crystallm")
TABLE = os.path.join(AUD, "energy_table.json")
ENTRIES = os.path.join(AUD, "mp_entries.json")
TIE = 0.005  # eV/atom: energies closer than this are a tie (Step 44)


def fh(x):
    try:
        return float(x)
    except Exception:
        return 9.0


def boot(vals, n=4000, seed=0):
    """95% bootstrap interval of the mean"""
    rng, m = random.Random(seed), []
    for _ in range(n):
        m.append(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals))
    m.sort()
    return [round(m[int(0.025 * n)], 1), round(m[int(0.975 * n) - 1], 1)]


def stage_hosts(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(HERE, "OnT"))
    from ont.hit import HierarchyTransformer
    from gen30k_templates import MODEL
    rows, split = {}, {}
    for s in ("train", "val", "test"):
        for r in json.load(gzip.open(os.path.join(DATA, f"kg_corpus_{s}.json.gz"), "rt", encoding="utf-8")):
            rows[r["id"]], split[r["id"]] = r, s
    ext = json.load(gzip.open(os.path.join(DATA, "kg_ext_pool.json.gz"), "rt", encoding="utf-8"))
    for r in ext:
        if r["id"] not in rows:
            rows[r["id"]], split[r["id"]] = r, "ext"
    vm = json.load(open(os.path.join(HERE, "data", "battgpt_abox_grow_5000_v2", "verbalizations_materials_full.json"), encoding="utf-8"))
    full = {k.split("/")[-1]: v for k, v in vm.items()}
    for r in ext:
        full.setdefault(r["id"], r["sentence"])
    res = json.load(open(os.path.join(OUT, "mixed_backtest.json")))["results"]
    T = []
    for t, r in res.items():
        if not r:
            continue
        order, found = [], set()
        for h, _, f in r["ewald"] + r["random"]:  # hosts in the backtest's order: lowest E_hull first
            if h not in order:
                order.append(h)
            if f:
                found.add(h)
        if len(order) >= 2 and all(h in full for h in order):
            T.append({"id": t, "hosts": order, "found": sorted(found), "split": split[t]})
    m = HierarchyTransformer.from_pretrained(a.model or MODEL).to("cuda").eval()

    def emb(texts):
        o = []
        for i in range(0, len(texts), 64):
            f = m.tokenize(texts[i:i + 64])
            f = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in f.items()}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                o.append(F.normalize(m(f)["sentence_embedding"].float(), dim=-1))
        return torch.cat(o)

    def qtext(r):  # as gen30k_mixed --stage score
        els = sorted(set(re.findall(r"[A-Z][a-z]?", r["formula"])))
        return "\n".join([f"Material: {r['formula']} (gen30k)", "Type: substance", f"Formula: {r['formula']}",
                          "Chemical system: " + "-".join(els), f"Sites: {r.get('n_atoms')}"])
    hid = sorted({h for x in T for h in x["hosts"]})
    he = dict(zip(hid, emb([full[h] for h in hid])))
    for x, q in zip(T, emb([qtext(rows[x["id"]]) for x in T])):
        x["kont"] = sorted(x["hosts"], key=lambda h: -float(he[h] @ q))

    def report(S):
        S = [x for x in S if x["found"] and len(x["found"]) < len(x["hosts"])]  # the choice of host matters
        if not S:
            return None
        n = len(S)
        k1 = [x["kont"][0] in x["found"] for x in S]
        rnd = [len(x["found"]) / len(x["hosts"]) for x in S]
        top = lambda key, k: round(100 * sum(any(h in x["found"] for h in x[key][:k]) for x in S) / n, 1)
        return {"targets": n, "kont_top1": top("kont", 1), "hull_top1": top("hosts", 1),
                "random_top1": round(100 * sum(rnd) / n, 1), "kont_top3": top("kont", 3), "hull_top3": top("hosts", 3),
                "kont_minus_random": round(100 * sum(p - q for p, q in zip(k1, rnd)) / n, 1),
                "ci95": boot([100 * (p - q) for p, q in zip(k1, rnd)])}
    rep = {"all": report(T), "not_train": report([x for x in T if x["split"] != "train"])}
    os.makedirs(AUD, exist_ok=True)
    json.dump({"report": rep, "targets": T}, open(os.path.join(AUD, "host_rank_backtest.json"), "w"))
    print(json.dumps(rep, indent=1))


def stage_bonds(a):
    from pymatgen.core import Structure
    from gen30k_compositions import physical
    v1 = os.path.join(OUT, "_v1")
    tot, ok, asis = collections.Counter(), collections.Counter(), collections.Counter()
    for r in json.load(open(os.path.join(v1, "templates_manifest.json")))["rows"]:
        try:
            s, x = physical(Structure.from_file(os.path.join(v1, r["file"])))
        except Exception:
            continue
        b = min(r["kont_rank"], 6)
        tot[b] += 1
        ok[b] += s is not None
        asis[b] += s is not None and x == 1.0
    rep = {("6+" if b == 6 else str(b)): {"n": tot[b], "pass": round(100 * ok[b] / tot[b], 1),
                                          "pass_as_built": round(100 * asis[b] / tot[b], 1)} for b in sorted(tot)}
    os.makedirs(AUD, exist_ok=True)
    json.dump(rep, open(os.path.join(AUD, "pass_by_rank.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def stage_fetch(a):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "battGPT"))
    from mp_api.client import MPRester
    from pipeline.config import PipelineConfig
    els = ["Li", "Al", "Fe", "Mn", "Ni", "V", "O"]
    with MPRester(PipelineConfig().mp_api_key, mute_progress_bars=True) as mpr:
        for attempt in range(4):  # the MP API drops connections now and then
            try:
                ents = mpr.get_entries_in_chemsys(els, additional_criteria={"thermo_types": ["GGA_GGA+U"]})
                break
            except Exception as ex:
                if attempt == 3:
                    raise
                print(f"retry after {ex.__class__.__name__}", flush=True)
                time.sleep(10 * (attempt + 1))
    # composition + MP2020-corrected energy is all a phase diagram needs (as stability_hull.py)
    out = [{"composition": {str(el): float(n) for el, n in en.composition.items()}, "energy": float(en.energy),
            "entry_id": str(en.entry_id)} for en in ents]
    os.makedirs(AUD, exist_ok=True)
    json.dump(out, open(ENTRIES, "w"))
    print(f"{len(out)} MP entries in {'-'.join(els)} and its sub-systems")


def stage_table(a):
    import torch
    from chgnet.model import StructOptimizer
    from pymatgen.core import Structure
    import gen30k_mixed as gm
    import gen30k_templates as gt
    from gen30k_compositions import physical
    os.makedirs(AUD, exist_ok=True)
    res = json.load(open(TABLE)) if os.path.exists(TABLE) else {}
    opt = StructOptimizer(use_device="cuda" if torch.cuda.is_available() else "cpu")

    def relax(s):
        r = opt.relax(s, fmax=0.1, steps=300, verbose=False)
        tr = r["trajectory"]
        return {"n": len(s), "e0": float(tr.energies[0]) / len(s), "e1": float(tr.energies[-1]) / len(s),
                "steps": len(tr.energies), "dv": r["final_structure"].volume / s.volume - 1}

    def run(key, cands):
        """cands: [(info, structure)] -> relaxed rows; a formula needs >= 3 to say anything"""
        if len(cands) < 3:
            res[key] = None
            return False
        rows = []
        for info, s in cands:
            try:
                rows.append({**info, **relax(s)})
            except Exception as ex:
                rows.append({**info, "error": str(ex)[:100]})
        res[key] = rows
        json.dump(res, open(TABLE, "w"))
        return True

    # ---- P2 templates
    rows = gt.pool_rows()
    d = json.load(open(gt.CANDS))["formulas"]
    sc = json.load(open(gt.SCORES))["scores"]

    def tbuild(v, cid):
        r = rows[cid]
        s, mapping = gt.substitute(v["formula"], r["formula"], r["cif"])
        if s is None or (v["kind"] == "oxide" and mapping.get("O") != "O"):
            return None, None
        return physical(s)

    keys = sorted(k for k, v in d.items() if len(v["candidates"]) >= 6 and v["kind"] == "oxide")
    random.Random(1).shuffle(keys)
    done, t0 = sum(1 for k in res if k.startswith("T|") and res[k]), time.time()
    for k in keys:
        if done >= a.templates:
            break
        if "T|" + k in res:
            continue
        v, built = d[k], {}
        rank = {cid: (i + 1, s) for i, (cid, s) in enumerate(sc[k])}
        hull = sorted(v["candidates"], key=lambda c: (fh(rows[c].get("e_above_hull")), c))
        rnd = v["candidates"][:]
        random.Random(k).shuffle(rnd)
        picks = collections.OrderedDict()  # template id -> why it is in the table

        def take(order, tag, n, tries):
            got = 0
            for cid in order[:tries]:
                if got >= n:
                    break
                if cid not in built:
                    built[cid] = tbuild(v, cid)
                if built[cid][0] is not None:
                    picks.setdefault(cid, []).append(tag)
                    got += 1
        take([c for c, _ in sc[k]], "kont", 4, 30)
        take(hull, "hull", 1, 30)
        take([c for c in rnd if c not in picks], "random", 3, 30)
        cands = [({"id": cid, "tags": tags, "kont_rank": rank.get(cid, (None, None))[0],
                   "kont_score": rank.get(cid, (None, None))[1], "e_hull_template": fh(rows[cid].get("e_above_hull")),
                   "template_formula": rows[cid]["formula"], "template_sg": rows[cid].get("space_group"),
                   "stretch": built[cid][1], "n_cands": len(v["candidates"])}, built[cid][0]) for cid, tags in picks.items()]
        if run("T|" + k, cands):
            done += 1
            if done % 20 == 0:
                print(f"templates {done}/{a.templates} ({(time.time() - t0) / 60:.0f} min)", flush=True)

    # ---- P3 mixed-site hosts
    plan, ms = json.load(open(gm.PLAN)), json.load(open(gm.MSCORES))
    hosts = {h["id"]: h for h in json.load(open(gm.HOSTS))}

    def mbuild(opts, h, how):
        o = min([o for o in opts if o["host"] == h], key=lambda o: (o["evenness"], o["n_atoms"]))
        shapes = gm.supercells(Structure.from_str(hosts[h]["cif"], fmt="cif"), o["mult"], n_shapes=1)
        if not shapes:
            return None, None
        _, scell = shapes[0]
        for _, s in gm.order(scell, o["counts"], 3, random.Random(0), starts=gm.a_starts(len(o["counts"])),
                             random_only=(how == "random"))[:6]:
            s, x = physical(gm.scale_volume(s, scell))
            if s is not None:
                return s, x
        return None, None

    keys = sorted(f"{s}|{f}" for s, p in plan.items() for f, opts in p.items()
                  if len(opts[0]["counts"]) > 1 and len({o["host"] for o in opts}) >= 4)
    random.Random(2).shuffle(keys)
    done, t0 = sum(1 for k in res if k.startswith("M|") and res[k]), time.time()
    for k in keys:
        if done >= a.mixed:
            break
        if "M|" + k in res:
            continue
        sysname, f = k.split("|")
        opts = plan[sysname][f]
        hs = sorted({o["host"] for o in opts})
        kont = sorted(hs, key=lambda h: -ms[k][h])
        hull = sorted(hs, key=lambda h: (fh(hosts[h]["e_above_hull"]), h))
        rnd = hs[:]
        random.Random(k).shuffle(rnd)
        order = collections.OrderedDict()
        for h in kont[:3]:
            order.setdefault(h, []).append("kont")
        order.setdefault(hull[0], []).append("hull")
        for h in rnd:
            if len(order) >= 6:
                break
            order.setdefault(h, []).append("random")
        cands = []
        for h, tags in order.items():
            s, x = mbuild(opts, h, "ewald")
            if s is not None:
                cands.append(({"id": h, "tags": tags, "order": "ewald", "kont_rank": kont.index(h) + 1,
                               "kont_score": ms[k][h], "hull_rank": hull.index(h) + 1,
                               "e_hull_template": fh(hosts[h]["e_above_hull"]), "template_formula": hosts[h]["formula"],
                               "template_sg": hosts[h]["space_group"], "stretch": x, "n_cands": len(hs)}, s))
        s, x = mbuild(opts, kont[0], "random")
        if s is not None and cands and cands[0][0]["id"] == kont[0]:
            cands.append(({**cands[0][0], "tags": ["random_order"], "order": "random", "stretch": x}, s))
        if run("M|" + k, cands):
            done += 1
            if done % 20 == 0:
                print(f"mixed {done}/{a.mixed} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print("done")


def hull_fn():
    """formula, energy per atom -> E above the MP hull (CHGNet's raw energy is on MP's corrected scale, Step 31)"""
    if not os.path.exists(ENTRIES):
        return None
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition
    ents = [PDEntry(Composition(e["composition"]), e["energy"], name=e["entry_id"]) for e in json.load(open(ENTRIES))]
    pds = {}

    def f(formula, e_atom):
        c = Composition(formula)
        cs = tuple(sorted(el.symbol for el in c.elements))
        if cs not in pds:
            pds[cs] = PhaseDiagram([e for e in ents if {el.symbol for el in e.composition.elements} <= set(cs)])
        return float(pds[cs].get_e_above_hull(PDEntry(c, e_atom * c.num_atoms)))
    return f


def stage_report(a):
    res = json.load(open(TABLE))
    eh = hull_fn()
    rep = {}

    def pick(rows, tag):
        return next((r for r in rows if tag in r["tags"]), None)

    def cmp(S, x, y):
        P = [(p["e1"], q["e1"]) for p, q in ((pick(r, x), pick(r, y)) for r in S) if p and q and p["id"] != q["id"]]
        d = [p - q for p, q in P]
        w, l = sum(v < -TIE for v in d), sum(v > TIE for v in d)
        return {"differ": len(d), f"{x}_lower": w, f"{y}_lower": l, "tie": len(d) - w - l,
                "median_dE_meV": round(1000 * statistics.median(d), 1) if d else None,
                "win_minus_loss_pts": round(100 * (w - l) / max(len(d), 1), 1),
                "ci95": boot([100 * ((v < -TIE) - (v > TIE)) for v in d]) if d else None}
    for kind, name in (("T|", "templates"), ("M|", "mixed")):
        S = []
        for k, rows in res.items():
            if k.startswith(kind) and rows:
                rows = [dict(r, formula=k.split("|")[-1]) for r in rows if "e1" in r]
                main = [r for r in rows if r.get("order") != "random"]
                if len(main) >= 3:
                    S.append(rows)
        if not S:
            continue
        r = {"formulas": len(S), "structures": sum(len(x) for x in S)}
        best = [min(x["e1"] for x in rows if x.get("order") != "random") for rows in S]
        for tag in ("kont", "hull", "random"):
            p = [(pick(rows, tag), b) for rows, b in zip(S, best)]
            p = [(x, b) for x, b in p if x]
            r[tag] = {"is_best_pct": round(100 * sum(x["e1"] <= b + TIE for x, b in p) / len(p), 1),
                      "median_above_best_meV": round(1000 * statistics.median(x["e1"] - b for x, b in p), 1),
                      "median_relax_drop_meV": round(1000 * statistics.median(x["e0"] - x["e1"] for x, _ in p), 1),
                      "median_abs_dV_pct": round(100 * statistics.median(abs(x["dv"]) for x, _ in p), 1)}
            if eh:
                h = [eh(x["formula"], x["e1"]) for x, _ in p]
                r[tag].update({"median_e_hull": round(statistics.median(h), 3),
                               "e_hull_le_0.1_pct": round(100 * sum(v <= 0.1 for v in h) / len(h), 1)})
        if eh:
            h = [eh(rows[0]["formula"], b) for rows, b in zip(S, best)]
            r["best_of_candidates"] = {"median_e_hull": round(statistics.median(h), 3),
                                       "e_hull_le_0.1_pct": round(100 * sum(v <= 0.1 for v in h) / len(h), 1)}
        r["kont_vs_random"], r["kont_vs_hull"], r["hull_vs_random"] = cmp(S, "kont", "random"), cmp(S, "kont", "hull"), cmp(S, "hull", "random")
        if kind == "M|":
            E = [(pick(rows, "kont"), pick(rows, "random_order")) for rows in S]
            d = [p["e1"] - q["e1"] for p, q in E if p and q]
            w, l = sum(v < -TIE for v in d), sum(v > TIE for v in d)
            r["ewald_vs_random_order"] = {"pairs": len(d), "ewald_lower": w, "random_lower": l, "tie": len(d) - w - l,
                                          "median_dE_meV": round(1000 * statistics.median(d), 1) if d else None}
        rep[name] = r
    json.dump(rep, open(os.path.join(AUD, "energy_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["hosts", "bonds", "fetch", "table", "report"])
    ap.add_argument("--model", default=None, help="hosts: retriever (default: P2's)")
    ap.add_argument("--templates", type=int, default=400, help="table: template formulas")
    ap.add_argument("--mixed", type=int, default=300, help="table: mixed-site formulas")
    a = ap.parse_args()
    {"hosts": stage_hosts, "bonds": stage_bonds, "fetch": stage_fetch, "table": stage_table,
     "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
