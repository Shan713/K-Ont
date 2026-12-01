"""Experiment A, step 2: training data and training for the three arms. Same start model (OnT-MiniLM-L12-galen),
same TBox replay, same optimiser steps, same batch, same seeds; only the way individuals enter differs.

  ont   OnT as published: trained on the dataset's TBox only (OnT's own prepared axioms). Individuals never seen.
  bx    OnT + Box2EL rewrite (the route OnT's paper points to): C(a) -> {a} subClassOf C and r(a,b) -> {a} subClassOf
        some r.{b}; the one-member class {a} is named by the individual's label. Rows are written exactly as OnT's
        prepare_ontology_data() writes them (OnT/ont/data/prepare.py: nf1 rows with random concept negatives, nf3 rows
        "r some B" with "r some X" negatives plus the exist row tying "r some B" to the rotation of B), 2 negatives
        per fact (the same number of rows per fact as K-Ont).
  kont  K-Ont: the rewrite, but {a} is the individual's DESCRIPTION; type rows with one sibling + one random
        negative; relation facts as exist rows (description of a vs the rotation of the target), in-batch exist
        negatives (the release run's setting).
  kanc  follow-up (DBpedia type-inference gap): kont plus one row per entailed ancestor class of each training
        individual (the reasoner's closure). Same step budget as kont. Its "type inference, seen" queries are then
        stated in training, so only the unseen settings measure inference for this arm.
  hit   baseline: HiT's recipe (Hierarchy Transformers, He et al. 2024; OnT's trainer uses HiT's own loss) on the
        same start model: individual -> every class it belongs to (transitive closure, as HiT trains on the
        closure), one sibling + one random negative each, descriptions as text; no relation facts, no exist rows
        beyond the TBox's own. Same step budget and TBox replay as kont.

Steps: K-Ont trains max(2 epochs, 600 steps); the other two arms get exactly that many steps (fractional epochs).

    .venv/Scripts/python.exe expA/train.py --dataset dbpedia --arm kont --seed 0
"""
import argparse
import collections
import json
import math
import os
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "expA")
ONT0 = "Hui97/OnT-MiniLM-L12-galen"
SEQ = {"dbpedia": 128, "wordnet": 128, "aifb": 256, "mutag": 256, "battery": 256}
TBOX = {"battery": os.path.join(HERE, "data", "battgpt_ont")}
OWL = {"battery": os.path.join(HERE, "data", "battgpt_tbox.owl")}
BATCH = 32


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def tbox_dir(ds):
    return TBOX.get(ds, os.path.join(HERE, "data", ds, "ont_tbox"))


def fanned_tbox(ds):
    out = []
    for r in read_jsonl(os.path.join(tbox_dir(ds), "train.jsonl")):
        out += [{"child": r["child"], "parent": r["parent"], "negative": [n]} for n in r["negative"] if n not in (r["child"], r["parent"])]
    return out


def ancestors(parents, c):
    out, front = set(), list(parents.get(c, []))
    while front:
        x = front.pop()
        if x not in out:
            out.add(x)
            front += parents.get(x, [])
    return out


def training_facts(G):
    """types and relations of training individuals (heldout facts were already removed by build.py)"""
    inds = G["inds"]
    for i, v in sorted(inds.items()):
        if v["split"] != "train":
            continue
        rels = [r for r in v["rels"] if r[1] != "i" or inds[r[2]]["split"] == "train"]
        yield i, v, rels


def replay(tbox, n_abox, rng):
    """the TBox as a 15% share of the type rows: repeated if small, sampled if large"""
    want = round(0.15 / 0.85 * n_abox)
    if len(tbox) >= want:
        return rng.sample(tbox, want)
    return tbox * max(1, round(want / max(len(tbox), 1)))


def rows_kont(G, rng, anc=False):
    L, P, inds = G["classes"], G["parents"], G["inds"]
    kids = collections.defaultdict(list)
    for c, ps in P.items():
        for p in ps:
            kids[p].append(c)
    allc = sorted(L)
    tt = lambda kind, t: L[t] if kind == "c" else t if kind == "l" else inds[t]["desc"]
    typ, ex = [], []
    for i, v, rels in training_facts(G):
        true = set(v["types"]) | {a for t in v["types"] for a in ancestors(P, t)}
        for c in v["types"]:
            sib = [s for p in P.get(c, []) for s in kids[p] if s not in true]
            rnd = rng.choice(allc)
            while rnd in true:
                rnd = rng.choice(allc)
            for n in ([rng.choice(sib)] if sib else [rng.choice([x for x in allc if x not in true])]) + [rnd]:
                typ.append({"child": v["desc"], "parent": L[c], "negative": [L[n]]})
        if anc:   # follow-up arm: the reasoner's closure, one row per entailed ancestor (random non-true negative)
            for c in sorted(true - set(v["types"])):
                n = rng.choice(allc)
                while n in true:
                    n = rng.choice(allc)
                typ.append({"child": v["desc"], "parent": L[c], "negative": [L[n]]})
        ex += [{"Concept": v["desc"], "role": r, "con": tt(k, t)} for r, k, t in rels]
    return typ, ex


def rows_hit(G, rng):
    L, P = G["classes"], G["parents"]
    kids = collections.defaultdict(list)
    for c, ps in P.items():
        for p in ps:
            kids[p].append(c)
    allc = sorted(L)
    typ = []
    for i, v, rels in training_facts(G):
        true = set(v["types"]) | {a for t in v["types"] for a in ancestors(P, t)}
        for c in sorted(true):
            sib = [s for p in P.get(c, []) for s in kids[p] if s not in true]
            negs = [rng.choice(sib)] if sib else []
            while len(negs) < 2:
                n = rng.choice(allc)
                if n not in true:
                    negs.append(n)
            for n in negs:
                typ.append({"child": v["desc"], "parent": L[c], "negative": [L[n]]})
    return typ, []


def rows_bx(G, rng):
    """OnT's prepare_ontology_data() rules applied to the Box2EL-rewritten ABox (nominal {a} named by label)"""
    L, inds = G["classes"], G["inds"]
    facts = list(training_facts(G))
    tname = lambda kind, t: L[t] if kind == "c" else t if kind == "l" else inds[t]["name"]
    concept_list = sorted(set(L.values()) | {v["name"] for _, v, _ in facts} |
                          {t for _, _, rels in facts for r, k, t in rels if k == "l"})
    typ, ex = [], []
    for i, v, rels in facts:
        for c in v["types"]:
            for n in [x for x in rng.sample(concept_list, 4) if x not in (L[c], v["name"])][:2]:
                typ.append({"child": v["name"], "parent": L[c], "negative": [n]})
        for r, k, t in rels:
            par = f"{r} some {tname(k, t)}"
            for n in [x for x in rng.sample(concept_list, 4) if x != tname(k, t)][:2]:
                typ.append({"child": v["name"], "parent": par, "negative": [f"{r} some {n}"]})
            ex.append({"Concept": par, "role": r, "con": tname(k, t)})
    return typ, ex


def build_rows(ds, arm, seed):
    G = json.load(open(os.path.join(OUT, ds, "graph.json"), encoding="utf-8"))
    rng = random.Random(seed)
    tbox = fanned_tbox(ds)
    tex = read_jsonl(os.path.join(tbox_dir(ds), "train_exist.jsonl"))
    # the K-Ont arm fixes the step budget for all three arms
    k_typ, k_ex = rows_kont(G, random.Random(seed))
    k_rows = len(k_typ) + len(replay(tbox, len(k_typ), random.Random(seed)))
    k_epochs = max(2.0, 600 * BATCH / k_rows)
    steps = math.ceil(k_rows / BATCH * k_epochs)
    if arm == "kont":
        typ, ex = k_typ, k_ex
    elif arm == "kanc":
        typ, ex = rows_kont(G, random.Random(seed), anc=True)
    elif arm == "hit":
        typ, ex = rows_hit(G, random.Random(seed))
    elif arm == "bx":
        typ, ex = rows_bx(G, rng)
    else:
        typ, ex = [], []
    pool = typ + (replay(tbox, len(k_typ), rng) if arm != "ont" else tbox)
    # every arm: one pass over exactly steps x batch rows (the pool shuffled and tiled), so the learning-rate
    # schedule is identical (OnT's fit() scales warm-up and eval/save with the epoch count)
    rows, n = [], steps * BATCH
    while len(rows) < n:
        p = pool[:]
        rng.shuffle(p)
        rows += p
    rows = rows[:n]
    rng.shuffle(ex)
    return rows, ex + tex, 1.0, steps, len(pool)


def stage_train(a):
    os.environ["ONT_MAX_SEQ"] = str(SEQ[a.dataset])
    sys.path.insert(0, os.path.join(HERE, "OnT"))
    from ont import pipeline
    ds, arm = a.dataset, a.arm
    out = os.path.join(OUT, ds, "runs", f"{arm}_s{a.seed}")
    if os.path.exists(os.path.join(out, "final")):
        print("exists:", out)
        return
    shutil.rmtree(out, ignore_errors=True)
    dd = os.path.join(out, "data")
    os.makedirs(dd)
    rows, ex, epochs, steps, pool = build_rows(ds, arm, a.seed)
    write_jsonl(os.path.join(dd, "train.jsonl"), rows)
    write_jsonl(os.path.join(dd, "train_exist.jsonl"), ex)
    for f in ("train_conj.jsonl", "val.json", "concept_names.json", "role_names.json", "role_inverse.json"):
        shutil.copy(os.path.join(tbox_dir(ds), f), os.path.join(dd, f))
    meta = {"dataset": ds, "arm": arm, "seed": a.seed, "distinct_rows": pool, "rows": len(rows), "exist_rows": len(ex), "epochs": epochs,
            "steps": steps, "batch": BATCH, "base": ONT0, "max_seq": SEQ[ds], "in_batch_exist": arm in ("kont", "kanc")}
    print(json.dumps(meta), flush=True)
    if a.dry:
        return
    t0 = time.time()
    pipeline.fit(owl_path=OWL.get(ds, os.path.join(HERE, "data", ds, "tbox.owl")), output_dir=out, num_epochs=epochs,
                 batch_size=BATCH, gradient_checkpointing=True, base_model=ONT0, select_best_epoch=False,
                 seed=8888 + a.seed, exist_in_batch_negatives=(arm in ("kont", "kanc")))
    for d in os.listdir(out):
        if d.startswith("checkpoint"):
            shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    meta["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"trained {ds} {arm}_s{a.seed} in {meta['minutes']} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--arm", required=True, choices=["ont", "bx", "kont", "kanc", "hit"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    stage_train(ap.parse_args())
