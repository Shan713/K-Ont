"""Experiment A, step 1: one uniform fact graph per dataset, with the seen / unseen splits and the test queries.

Output: data/expA/<ds>/graph.json
  classes   {class id: label}            parents {class id: [parent ids]}
  inds      {ind id: {name, desc, types: [class ids] (direct, stated), rels: [[role label, kind, target]], split}}
            kind "c" = target is a class, "l" = a named thing that is only ever a target (topic, project: text = its
            label in every model), "i" = another individual (text = that individual's name or description)
            split: train (in training), val (lambda / scorer choice only), test (never in training = unseen)
  heldout   facts of TRAINING individuals kept out of training (the "seen individuals, new facts" setting)
            [ind, "type", class] or [ind, role, kind, target]

Rules that keep the comparison fair
  * A description never states a fact that is a test target: types and the target roles are removed from it.
    It holds the individual's own attributes (abstract, gloss, numbers, publication titles ...).
  * A training fact whose target is a non-training individual is dropped (that individual would leak in).
  * name = the individual's label, the only thing the Box2EL rewrite ({a} as a one-member class) gives OnT.

    .venv/Scripts/python.exe expA/build.py --dataset all
"""
import argparse
import collections
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "expA")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "malware"))
sys.path.insert(0, os.path.join(HERE, "bench"))


def clip(t, n=60):
    w = re.sub(r"\s+", " ", t).strip().split(" ")
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def save(ds, G):
    os.makedirs(os.path.join(OUT, ds), exist_ok=True)
    json.dump(G, open(os.path.join(OUT, ds, "graph.json"), "w", encoding="utf-8"), indent=0)
    inds = G["inds"]
    cnt = collections.Counter(v["split"] for v in inds.values())
    nt = sum(len(v["types"]) for v in inds.values())
    nr = collections.Counter(r[0] for v in inds.values() for r in v["rels"])
    ho = collections.Counter("type" if h[1] == "type" else h[1] for h in G["heldout"])
    print(f"{ds}: {len(G['classes'])} classes, individuals {dict(cnt)}, type facts {nt}, relation facts {dict(nr)}, "
          f"held out (seen) {dict(ho)}")
    ex = next(v for v in inds.values() if v["split"] == "train")
    print("  example:", json.dumps({k: (v[:160] if isinstance(v, str) else v) for k, v in ex.items()})[:600])


def hold_out(G, rng, frac_rel=0.2, type_ids=()):
    """move a share of the training individuals' relation facts (and the given type facts) to heldout"""
    inds = G["inds"]
    for i, v in sorted(inds.items()):
        if v["split"] != "train":
            continue
        keep = []
        for r in v["rels"]:
            if r[1] == "i" and inds[r[2]]["split"] != "train":
                continue   # target never trained: not a training fact, and not a seen-setting query
            if rng.random() < frac_rel:
                G["heldout"].append([i, r[0], r[1], r[2]])
            else:
                keep.append(r)
        v["rels"] = keep
    for i, c in type_ids:
        inds[i]["types"].remove(c)
        G["heldout"].append([i, "type", c])


def direct(types, parents):
    """drop stated types that are ancestors of another stated type"""
    anc = set()
    for t in types:
        front = list(parents.get(t, []))
        while front:
            x = front.pop()
            if x not in anc:
                anc.add(x)
                front += parents.get(x, [])
    return sorted(t for t in set(types) if t not in anc)


# ---------------------------------------------------------------- datasets
def build_dbpedia(rng):
    D = json.load(open(os.path.join(HERE, "data", "dbpedia", "data.json"), encoding="utf-8"))
    parents = {c: [D["parent"][c]] if c in D["parent"] else [] for c in D["labels"]}
    inds = {}
    for i, v in D["individuals"].items():
        s = v["sentence"]
        m = re.match(r"^(.{2,80}?)\s*(?:\(|,)?\s*\b(?:is|was|are|were|has|had|refers)\b", s)
        name = (m.group(1) if m else " ".join(s.split()[:4])).strip(" ,(")
        name = re.sub(r"\s*\(.*$", "", name) or " ".join(s.split()[:4])
        split = {"train": "train", "val": "val", "test": "test", "unseen": "test"}[v["split"]]
        inds[i] = {"name": name, "desc": s, "types": [v["classes"][-1]], "rels": [], "split": split,
                   **({"unseen_class": True} if v["split"] == "unseen" else {})}
    G = {"classes": D["labels"], "parents": parents, "inds": inds, "heldout": []}
    hold_out(G, rng)
    return G


def build_wordnet(rng):
    import nltk
    nltk.data.path.insert(0, os.path.join(HERE, "data", "wordnet", "nltk_data"))
    from nltk.corpus import wordnet as wn
    D = json.load(open(os.path.join(HERE, "data", "wordnet", "data.json"), encoding="utf-8"))
    inds = {}
    for i, v in D["individuals"].items():
        s = wn.synset(i)
        name = s.lemmas()[0].name().replace("_", " ")
        rels = []
        for h in s.part_holonyms() + s.member_holonyms():
            if h.name() in D["individuals"]:
                rels.append(["part of", "i", h.name()])
            elif h.name() in D["labels"]:
                rels.append(["part of", "c", h.name()])
        inds[i] = {"name": name, "desc": v["sentence"], "types": sorted(set(v["classes"])), "rels": rels, "split": v["split"]}
    G = {"classes": D["labels"], "parents": D["parents"], "inds": inds, "heldout": []}
    multi = [i for i, v in sorted(inds.items()) if v["split"] == "train" and len(v["types"]) > 1]
    pick = rng.sample(multi, len(multi) // 2)
    hold_out(G, rng, type_ids=[(i, rng.choice(inds[i]["types"])) for i in pick])
    return G


def split3(ids, rng, f_val, f_test):
    ids = sorted(ids)
    rng.shuffle(ids)
    nv, nt = round(f_val * len(ids)), round(f_test * len(ids))
    return {i: ("val" if k < nv else "test" if k < nv + nt else "train") for k, i in enumerate(ids)}


def rdf_graph(ds):
    import kont_rdf as K
    cfg = K.CFG[ds]
    T = list(K.triples(ds))
    typ, sub = collections.defaultdict(set), set()
    for s, p, (k, o) in T:
        if p == K.RDF_TYPE and k == "uri":
            typ[s].add(o)
        if p == K.SUBCLASS and k == "uri" and not s.startswith("_:") and not o.startswith("_:"):
            sub.add((s, o))
    classes = {c for pair in sub for c in pair if c.startswith(cfg["ns"])} | \
              {c for v in typ.values() for c in v if c.startswith(cfg["ns"])}
    labels = {K.local(c): K.words(K.local(c)) for c in classes}
    parents = collections.defaultdict(list)
    for ch, p in sub:
        if ch in classes and p in classes:
            parents[K.local(ch)].append(K.local(p))
    out_e, in_e, lit = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(dict)
    for s, p, (k, o) in T:
        if k == "lit":
            lit[s][K.local(p)] = o
        elif p != K.RDF_TYPE:
            out_e[s].append((K.local(p), o))
            in_e[o].append((K.local(p), s))
    ctypes = lambda n: sorted(K.local(c) for c in typ[n] if c in classes)
    D = json.load(open(os.path.join(HERE, "data", ds, "individuals.json"), encoding="utf-8"))
    return K, cfg, labels, {c: sorted(set(v)) for c, v in parents.items()}, out_e, in_e, lit, ctypes, typ, D


def build_aifb(rng):
    K, cfg, labels, parents, out_e, in_e, lit, ctypes, typ, D = rdf_graph("aifb")
    for c in labels:
        parents.setdefault(c, [])
    groups = {n for n, ts in typ.items() if cfg["ns"] + "ResearchGroup" in ts}
    name = lambda n: re.sub(r"\s+", " ", lit[n].get("name", lit[n].get("title", ""))).strip()
    sp = split3(D["ids"], rng, 0.1, 0.3)
    inds = {}
    for c in D["ids"]:
        pubs = ({o for p, o in out_e[c] if p == "publication"} | {s for p, s in in_e[c] if p == "author"}) - groups
        topics = {name(o) for pb in pubs for p, o in out_e[pb] if p == "isAbout" and o not in groups and name(o)}
        topics |= {name(s) for p, s in in_e[c] if p == "isWorkedOnBy" and s not in groups and name(s)}
        projs = {name(o) for p, o in out_e[c] if p == "worksAtProject" and o not in groups and name(o)}
        ptypes = collections.Counter(t for pb in pubs for t in ctypes(pb) if t != "Publication")
        years = sorted(int(lit[pb]["year"]) for pb in pubs if lit[pb].get("year", "").isdigit())
        titles = sorted({name(pb) for pb in pubs if name(pb)})
        rng2 = random.Random(c)
        titles = rng2.sample(titles, min(6, len(titles)))
        lines = [f"Person: {name(c) or K.local(c)}", f"Publications: {len(pubs)}" +
                 (f" ({', '.join(f'{labels[k]} x{v}' for k, v in ptypes.most_common())})" if ptypes else "")]
        if years:
            lines.append(f"Years: {years[0]} to {years[-1]}")
        if titles:
            lines.append("Titles: " + "; ".join(clip(t, 14) for t in titles))
        rels = [["is about", "l", t] for t in sorted(topics)] + [["works at project", "l", p] for p in sorted(projs)]
        inds[K.local(c)] = {"name": name(c) or K.local(c), "desc": "\n".join(lines),
                            "types": direct(ctypes(c), parents), "rels": rels, "split": sp[c]}
    G = {"classes": labels, "parents": parents, "inds": inds, "heldout": []}
    tr = [i for i, v in sorted(inds.items()) if v["split"] == "train" and any(t != "Person" for t in v["types"]) and v["rels"]]
    pick = rng.sample(tr, round(0.2 * len(tr)))
    hold_out(G, rng, type_ids=[(i, next(t for t in inds[i]["types"] if t != "Person")) for i in pick])
    return G


def build_mutag(rng):
    K, cfg, labels, parents, out_e, in_e, lit, ctypes, typ, D = rdf_graph("mutag")
    for c in labels:
        parents.setdefault(c, [])
    sp = split3(D["ids"], rng, 0.1, 0.3)
    inds = {}
    for c in D["ids"]:
        r = D["recs"][c]
        f = lambda d, k=14: ", ".join(f"{n} x{v}" for n, v in list(d.items())[:k])
        lines = [f"Compound {K.local(c)}", f"Atoms: {r['n_atoms']} ({f(r['atoms'])})", f"Bonds: {f(r['bonds'])}",
                 f"Charge: {r['charge'][0]:.2f} to {r['charge'][1]:.2f}"]
        if r["tests"]:
            lines.append("Tests: " + ", ".join(f"{K.words(k)} {v}" for k, v in r["tests"].items()))
        structs = sorted({t for o in [o for p, o in out_e[c] if p == "hasStructure"] for t in ctypes(o)} - {"Structure"})
        inds[K.local(c)] = {"name": K.local(c), "desc": "\n".join(lines), "types": direct(ctypes(c), parents),
                            "rels": [["has structure", "c", s] for s in structs], "split": sp[c]}
    G = {"classes": labels, "parents": parents, "inds": inds, "heldout": []}
    hold_out(G, rng)
    return G


def build_battery(rng):
    base = os.path.join(HERE, "data", "battgpt_abox_grow_5000_v2")
    E = json.load(open(os.path.join(base, "entities.json"), encoding="utf-8"))
    VM = json.load(open(os.path.join(base, "verbalizations_materials_full.json"), encoding="utf-8"))
    VC = json.load(open(os.path.join(base, "verbalizations_crystals_full.json"), encoding="utf-8"))
    cn = json.load(open(os.path.join(HERE, "data", "battgpt_ont", "concept_names.json")))
    classes = {v: v for v in cn.values()}           # TBox classes, id = label
    parents = {c: [] for c in classes}
    for r in [json.loads(l) for l in open(os.path.join(HERE, "data", "battgpt_ont", "train.jsonl"))]:
        if r["parent"] in classes and r["child"] in classes and r["parent"] not in parents[r["child"]]:
            parents[r["child"]].append(r["parent"])
    role_cls = {"PositiveElectrode": "positive electrode role", "NegativeElectrode": "negative electrode role"}
    fam_cls = {"NASICONStructure": "NASICON structure", "LayeredOxideStructure": "layered oxide structure",
               "GarnetStructure": "garnet structure", "OlivineStructure": "olivine structure",
               "PerovskiteStructure": "perovskite structure", "SpinelStructure": "spinel structure",
               "ArgyroditeStructure": "argyrodite structure", "RockSaltStructure": "rock salt structure",
               "LGPSStructure": "LGPS type structure"}
    strip = lambda t, keys: "\n".join(l for l in t.split("\n") if l.split(":")[0].strip().lower() not in keys)
    sp = split3(list(E["materials"]), rng, 0.1, 0.2)
    inds = {}
    for k, m in E["materials"].items():
        rels = [["has structure", "i", m["structure"]]]
        if m["battery_role"] in role_cls:
            rels.append(["belongs to electrode", "c", role_cls[m["battery_role"]]])
        inds[k] = {"name": m["label"], "desc": strip(VM[k], {"type", "structure"}), "types": ["substance"], "rels": rels, "split": sp[k]}
        c = E["crystals"][m["structure"]]
        crels = [["has structure family", "c", fam_cls[c["structure_family"]]]] if c.get("structure_family") in fam_cls else []
        inds[m["structure"]] = {"name": c["label"], "desc": strip(VC[m["structure"]], {"type"}), "types": ["crystal structure"],
                                "rels": crels, "split": sp[k]}
    G = {"classes": classes, "parents": parents, "inds": inds, "heldout": []}
    hold_out(G, rng)
    return G


BUILDERS = {"dbpedia": build_dbpedia, "wordnet": build_wordnet, "aifb": build_aifb, "mutag": build_mutag, "battery": build_battery}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    a = ap.parse_args()
    for ds in (BUILDERS if a.dataset == "all" else [a.dataset]):
        save(ds, BUILDERS[ds](random.Random(0)))
