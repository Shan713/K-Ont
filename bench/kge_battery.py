"""Step 79b: hyperbolic KG embeddings (MuRP, RotH) vs K-Ont on the battery KG's real held-out task (Block 4).

Task (same as Step 40 / kg_rerank.py): for each of the 902 K-Ont-unseen target materials, rank its candidates
(pool materials with the same anonymous formula); right = the top candidate has the target's space group.

What each model may know about a target: what K-Ont's retriever reads (kg_retriever_ft.target_text) --
formula, chemical system, computed properties, metallic / stable, battery role, the cell's site counts --
and NOT its space group, crystal system, structure family, lattice, volume or density.

KG for MuRP / RotH (one triple per fact, inverses added):
  material  hasElement      element          (from the formula)
  material  hasCount        "Li:2"           (atoms of each element in the cell = the prompt's Sites line)
  material  hasNSites       "n=8"
  material  hasChemsys      "Li-Mn-O"
  material  has<prop>       "<prop>:bin k"   (10 quantile bins: band gap, formation energy, hull energy, Fermi
                                              energy, magnetisation, bulk / shear modulus, Poisson ratio)
  material  isMetal / isStable  true|false
  material  hasRole         battery role
  material  hasSpaceGroup / hasCrystalSystem / hasFamily   -- ONLY for pool (K-Ont-seen) training materials
Targets and the 387 seen-val materials are in the graph with all their allowed facts but no structure triples
(transductive and generous to the baselines: they get a trained vector for every target).

Scorers (picked on seen-val, then applied once to the 902):
  link   score(target, hasSpaceGroup, SG of candidate)  -- the KG model's own link prediction
  dist   -d(target, candidate) on the entity ball

    .venv/Scripts/python.exe bench/kge_battery.py [--epochs 300] [--seeds 0 1 2]
Output: data/crystallm/kge_battery.json, printed table.
"""
import argparse
import gzip
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bench"))
import kge  # noqa: E402

DATA = os.path.join(HERE, "data", "crystallm")
ENT = os.path.join(HERE, "data", "battgpt_abox_grow_5000_v2", "entities.json")
PROPS = ("band_gap", "formation_energy_per_atom", "energy_above_hull", "e_fermi", "total_magnetization",
         "bulk_modulus", "shear_modulus", "poisson_ratio")
STRUCT = ("hasSpaceGroup", "hasCrystalSystem", "hasFamily")


def parse(formula):
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", formula):
        out[el] = out.get(el, 0) + (float(n) if n else 1.0)
    return out


def build():
    rows = {r["id"]: r for s in ("train", "val", "test")
            for r in json.load(gzip.open(os.path.join(DATA, f"kg_corpus_{s}.json.gz"), "rt", encoding="utf-8"))}
    pool = json.load(open(os.path.join(DATA, "kg_pool.json")))
    mats = json.load(open(ENT, encoding="utf-8"))["materials"]
    hidden = set(pool["targets"]) | set(pool["targets_no_candidate"]) | set(pool["seen_val"])
    vals = {p: np.array([m["properties"][p]["value"] for m in mats.values()
                         if p in m.get("properties", {}) and m["properties"][p].get("value") is not None]) for p in PROPS}
    edges = {p: np.quantile(v, np.linspace(0, 1, 11)[1:-1]) for p, v in vals.items()}
    ents, rels, tri = {}, {}, []
    E = lambda n: ents.setdefault(n, len(ents))
    R = lambda n: rels.setdefault(n, len(rels))
    for key, m in mats.items():
        mid = key.split("/")[-1]
        h = E("mat:" + mid)
        comp = parse(m["formula"])
        r = rows.get(mid)
        for el in comp:
            tri.append((h, R("hasElement"), E("el:" + el)))
        if r is not None:
            z = r["n_atoms"] / sum(comp.values())
            for el, n in comp.items():
                tri.append((h, R("hasCount"), E(f"cnt:{el}:{round(n * z)}")))
            tri.append((h, R("hasNSites"), E(f"n={r['n_atoms']}")))
        tri.append((h, R("hasChemsys"), E("sys:" + m["chemsys"])))
        for p in PROPS:
            v = m.get("properties", {}).get(p, {}).get("value")
            if v is not None:
                tri.append((h, R("has_" + p), E(f"{p}:{int(np.searchsorted(edges[p], v))}")))
        tri.append((h, R("isMetal"), E(f"metal:{m['is_metal']}")))
        tri.append((h, R("isStable"), E(f"stable:{m['is_stable']}")))
        if m.get("battery_role"):
            tri.append((h, R("hasRole"), E("role:" + str(m["battery_role"]))))
        if r is not None and mid not in hidden:
            tri.append((h, R("hasSpaceGroup"), E(f"sg:{r['space_group']}")))
            tri.append((h, R("hasCrystalSystem"), E("cs:" + str(r["crystal_system"]))))
            if r.get("structure_family"):
                tri.append((h, R("hasFamily"), E("fam:" + r["structure_family"])))
    # every space group an evaluated candidate can have must exist as an entity
    for r in rows.values():
        E(f"sg:{r['space_group']}")
    nr = len(rels)
    T = torch.tensor(sorted(set(tri)))
    T = torch.cat([T, T[:, [2, 1, 0]] + torch.tensor([0, nr, 0])])
    return rows, pool, ents, rels, T


def evaluate(m, ids, rows, pool, ents, rels, scorer):
    """right-SG@1 per target (list of 0/1) under one scorer"""
    dev = m.ent.device
    out = []
    pts, _ = m.points(rels["hasSpaceGroup"]) if scorer == "dist" else (None, None)
    for t in ids:
        cands = [c for c in pool["candidates"][t] if c in rows]
        if not cands:
            continue
        h = ents["mat:" + t]
        with torch.no_grad():
            if scorer == "link":
                sgs = [ents[f"sg:{rows[c]['space_group']}"] for c in cands]
                s = m.score(torch.tensor([h] * len(cands), device=dev),
                            torch.tensor([rels["hasSpaceGroup"]] * len(cands), device=dev),
                            torch.tensor(sgs, device=dev)).cpu().numpy()
            else:
                ci = torch.tensor([ents["mat:" + c] for c in cands], device=dev)
                c = m.c(torch.tensor([rels["hasSpaceGroup"]], device=dev))
                s = -kge.dist(pts[h].unsqueeze(0), pts[ci], c).cpu().numpy()
        best = cands[int(np.argmax(s))]
        out.append(int(rows[best]["space_group"] == rows[t]["space_group"]))
    return out


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [round(100 * x.mean(), 1), round(100 * np.percentile(b, 2.5), 1), round(100 * np.percentile(b, 97.5), 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dims", type=int, nargs="+", default=[32, 64])
    a = ap.parse_args()
    rows, pool, ents, rels, T = build()
    print(f"battery KG: {len(ents)} entities, {len(rels)} relations, {len(T)} triples (with inverses)", flush=True)
    val = [t for t in pool["seen_val"] if pool["candidates"].get(t)]
    targets = pool["targets"]
    res = {"n_val": len(val), "n_targets": len(targets), "runs": {}}
    per_target = {}
    for kind in ("murp", "roth"):
        for seed in a.seeds:
            best = None
            for dim in a.dims:
                t0 = time.time()
                m = kge.train(kind, T, len(ents), 2 * len(rels), dim=dim, epochs=a.epochs, seed=seed,
                              log=lambda s: print(s, flush=True),
                              eval_fn=lambda mm: float(np.mean(evaluate(mm, val, rows, pool, ents, rels, "link"))),
                              eval_every=25)
                for sc in ("link", "dist"):
                    v = float(np.mean(evaluate(m, val, rows, pool, ents, rels, sc)))
                    print(f"{kind} s{seed} dim {dim} {sc}: val right-SG@1 {100 * v:.1f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                    if best is None or v > best[0]:
                        best = (v, dim, sc, m)
            v, dim, sc, m = best
            hits = evaluate(m, targets, rows, pool, ents, rels, sc)
            key = f"{kind}_s{seed}"
            per_target[key] = hits
            res["runs"][key] = {"dim": dim, "scorer": sc, "val": round(100 * v, 1), "targets": boot(hits)}
            print(key, res["runs"][key], flush=True)
            json.dump(res, open(os.path.join(DATA, "kge_battery.json"), "w"), indent=1)
    # comparison with the Step 40 retrievers, same 902 targets, paired bootstrap
    picks = json.load(open(os.path.join(DATA, "kg_rerank.json")))["picks"]
    tgt = [t for t in targets if any(c in rows for c in pool["candidates"][t])]
    ref = {n: [int(picks[n][t][1]) for t in tgt] for n in ("composition rule", "ft_kont alone", "prompt+kg+ft_kont")}
    res["reference"] = {n: boot(v) for n, v in ref.items()}
    res["paired"] = {}
    rng = np.random.default_rng(0)
    for key, hits in per_target.items():
        for n in ("ft_kont alone", "prompt+kg+ft_kont"):
            d = np.array(ref[n]) - np.array(hits)
            b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            res["paired"][f"{n} - {key}"] = [round(100 * d.mean(), 1), round(100 * np.percentile(b, 2.5), 1),
                                             round(100 * np.percentile(b, 97.5), 1)]
    json.dump(res, open(os.path.join(DATA, "kge_battery.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
    for k, v in res["runs"].items():
        print(k, v)


if __name__ == "__main__":
    main()
