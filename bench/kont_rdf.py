"""K-Ont vs OnT on two public RDF knowledge-graph benchmarks (Step 73): MUTAG and AIFB.

The heart / malware protocol (heart/kont_heart.py, malware/kont_malware.py) on graphs that were not built by us:
  mutag  340 chemical compounds (DL-Learner carcinogenesis ontology): atoms, bonds, ring / functional-group
         structures, laboratory test flags. Label: mutagenic or not (2 classes).
  aifb   176 members of the AIFB institute (SWRC ontology): position, publications, research topics, projects.
         Label: research group (4 classes).
Data: the R-GCN benchmark copies (github.com/tkipf/relational-gcn; Ristoski et al. 2016), label relations already
stripped by the benchmark. For aifb every triple that touches a research-group node is dropped as well.

Feature sets per individual (as heart / malware)
  raw       the graph's facts about the individual as a table (counts / multi-hot / numbers)
  ont       standard OnT trained on the dataset's class hierarchy only. OnT has no entry for an individual, so an
            individual = the mean OnT encoding of each group of its concept names, concatenated
  kont      K-Ont: class hierarchy + the fold's TRAINING individuals (one sentence each, typed under their class,
            linked by the dataset's relations). An individual = K-Ont's encoding of its sentence
  base      the untrained start model (OnT-MiniLM-L12-galen) on the same sentence
  raw+ont, raw+kont, raw+base
Embeddings -> tangent space -> PCA 16 fitted on the training fold. Stratified 5-fold x 2. Classifiers: logistic
regression, random forest, RBF-SVM, gradient boosting, MLP (2 x 64). Metrics: accuracy, macro-F1, ROC-AUC (one-vs-rest
for 4 classes). Paired Wilcoxon over the 10 folds. Also: share of held-out individuals whose own class is ranked
first among all class names by OnT's subsumption score (typing).

    .venv/Scripts/python.exe bench/kont_rdf.py --dataset mutag --stage prep
    .venv/Scripts/python.exe -m tbox.prepare --owl data/mutag/tbox.owl --out-dir data/mutag/ont_tbox
    .venv/Scripts/python.exe bench/kont_rdf.py --dataset mutag --stage ont
    .venv/Scripts/python.exe bench/kont_rdf.py --dataset mutag --stage folds
    .venv/Scripts/python.exe bench/kont_rdf.py --dataset mutag --stage eval
(the same five commands with --dataset aifb and data/aifb)
"""
import argparse
import collections
import gzip
import json
import os
import random
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ONT_MAX_SEQ", "512")
sys.path.insert(0, os.path.join(HERE, "OnT"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "heart"))
sys.path.insert(0, os.path.join(HERE, "malware"))
from kont_heart import encode, encode_base, folds, read_jsonl, write_jsonl  # noqa: E402
from build_tbox import words  # noqa: E402

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SUBCLASS = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
CFG = {
    "mutag": {"ns": "http://dl-learner.org/carcinogenesis#", "label_col": "label_mutagenic", "top": "compound",
              "negatives": ["atom", "bond", "structure", "ring"],
              "roles": {"hasAtom": "has atom", "hasBond": "has bond", "hasStructure": "has structure"},
              "exist": [("Compound", "hasAtom", "Atom"), ("Compound", "hasBond", "Bond")]},
    "aifb": {"ns": "http://swrc.ontoware.org/ontology#", "label_col": "label_affiliation", "top": "person",
             "negatives": ["publication", "project", "research topic", "organization"],
             "roles": {"publication": "has publication", "isAbout": "is about", "worksAtProject": "works at project"},
             "exist": [("Publication", "author", "Person")]},
}


def local(u):
    return re.split(r"[#/]", u.rstrip("/"))[-1]


def triples(ds):
    for line in gzip.open(os.path.join(HERE, "data", ds, "download", f"{ds}_stripped.nt.gz"), "rt", encoding="utf-8", errors="replace"):
        m = re.match(r"(\S+) (\S+) (.*) \.\s*$", line)
        if not m:
            continue
        s, p, o = m.groups()
        if o.startswith('"'):
            lit = re.match(r'"((?:[^"\\]|\\.)*)"', o)
            yield s.strip("<>"), p.strip("<>"), ("lit", lit.group(1) if lit else "")
        else:
            yield s.strip("<>"), p.strip("<>"), ("uri", o.strip("<>"))


# ---------------------------------------------------------------- prep
def stage_prep(a):
    import csv
    ds, cfg = a.dataset, CFG[a.dataset]
    out = os.path.join(HERE, "data", ds)
    T = list(triples(ds))
    typ, sub = collections.defaultdict(set), set()
    for s, p, (k, o) in T:
        if p == RDF_TYPE and k == "uri":
            typ[s].add(o)
        if p == SUBCLASS and k == "uri" and not s.startswith("_:") and not o.startswith("_:"):
            sub.add((s, o))
    classes = {c for pair in sub for c in pair if c.startswith(cfg["ns"])} | \
              {c for v in typ.values() for c in v if c.startswith(cfg["ns"])}
    cname = {c: words(local(c)) for c in classes}
    # schema OWL for standard OnT (classes, named subclass axioms, the relations, a few existentials true of the data)
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;")
    x = ['<?xml version="1.0"?>', '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" '
         'xmlns:owl="http://www.w3.org/2002/07/owl#">', f'<owl:Ontology rdf:about="{cfg["ns"].rstrip("#")}"/>']
    for r, lab in cfg["roles"].items():
        x.append(f'<owl:ObjectProperty rdf:about="{cfg["ns"]}{r}"><rdfs:label xml:lang="en">{lab}</rdfs:label></owl:ObjectProperty>')
    for r in {e[1] for e in cfg["exist"]} - set(cfg["roles"]):
        x.append(f'<owl:ObjectProperty rdf:about="{cfg["ns"]}{r}"><rdfs:label xml:lang="en">{words(r)}</rdfs:label></owl:ObjectProperty>')
    for c in sorted(classes):
        x.append(f'<owl:Class rdf:about="{esc(c)}"><rdfs:label xml:lang="en">{esc(cname[c])}</rdfs:label>')
        x += [f'  <rdfs:subClassOf rdf:resource="{esc(p)}"/>' for ch, p in sorted(sub) if ch == c and p in classes]
        for d, r, rg in cfg["exist"]:
            if c == cfg["ns"] + d:
                x.append(f'  <rdfs:subClassOf><owl:Restriction><owl:onProperty rdf:resource="{cfg["ns"]}{r}"/>'
                         f'<owl:someValuesFrom rdf:resource="{cfg["ns"]}{rg}"/></owl:Restriction></rdfs:subClassOf>')
        x.append("</owl:Class>")
    x.append("</rdf:RDF>")
    open(os.path.join(out, "tbox.owl"), "w", encoding="utf-8").write("\n".join(x))

    rows = list(csv.DictReader(open(os.path.join(out, "download", "completeDataset.tsv"), encoding="utf-8"), delimiter="\t"))
    idcol = [k for k in rows[0] if k not in ("id", cfg["label_col"])][0]
    labs = sorted({r[cfg["label_col"]] for r in rows})
    label = {r[idcol]: labs.index(r[cfg["label_col"]]) for r in rows}
    out_e = collections.defaultdict(list)
    in_e = collections.defaultdict(list)
    lit = collections.defaultdict(dict)
    for s, p, (k, o) in T:
        if k == "lit":
            lit[s][local(p)] = o
        elif p != RDF_TYPE:
            out_e[s].append((local(p), o))
            in_e[o].append((local(p), s))
    tname = lambda n: sorted(cname[c] for c in typ[n] if c in cname)
    recs, sents = {}, {}
    if ds == "mutag":
        for c in sorted(label):
            atoms = [o for p, o in out_e[c] if p == "hasAtom"]
            bonds = [o for p, o in out_e[c] if p == "hasBond"]
            structs = [o for p, o in out_e[c] if p == "hasStructure"]
            cnt = lambda ns: dict(collections.Counter(t for n in ns for t in tname(n) if t not in ("atom", "bond", "structure")).most_common())
            ch = [float(lit[n]["charge"]) for n in atoms if "charge" in lit[n]]
            tests = {k: v for k, v in sorted(lit[c].items())}
            rec = {"class": "compound", "atoms": cnt(atoms), "bonds": cnt(bonds), "structures": cnt(structs), "tests": tests,
                   "n_atoms": len(atoms), "charge": [min(ch), max(ch)] if ch else [0.0, 0.0]}
            recs[c] = rec
            f = lambda d, k=14: ", ".join(f"{n} x{v}" for n, v in list(d.items())[:k])
            lines = ["Type: compound", f"Atoms: {len(atoms)} ({f(rec['atoms'])})", f"Bonds: {f(rec['bonds'])}"]
            if rec["structures"]:
                lines.append(f"Structures: {f(rec['structures'])}")
            lines.append(f"Charge: {rec['charge'][0]:.2f} to {rec['charge'][1]:.2f}")
            if tests:
                lines.append("Tests: " + ", ".join(f"{words(k)} {v}" for k, v in tests.items()))
            sents[c] = "\n".join(lines)
            rec["groups"] = {"has atom": sorted(rec["atoms"]), "has structure": sorted(rec["structures"]), "has bond": sorted(rec["bonds"])}
    else:
        groups = {n for n, ts in typ.items() if cfg["ns"] + "ResearchGroup" in ts} | {r[cfg["label_col"]] for r in rows}
        name = lambda n: re.sub(r"\s+", " ", lit[n].get("name", lit[n].get("title", ""))).strip()
        for c in sorted(label):
            pubs = {o for p, o in out_e[c] if p == "publication"} | {s for p, s in in_e[c] if p == "author"}
            pubs -= groups
            topics = collections.Counter(name(o) for pb in pubs for p, o in out_e[pb] if p == "isAbout" and o not in groups and name(o))
            topics.update(name(s) for p, s in in_e[c] if p == "isWorkedOnBy" and s not in groups and name(s))
            projs = sorted({name(o) for p, o in out_e[c] if p == "worksAtProject" and o not in groups and name(o)})
            ptypes = collections.Counter(t for pb in pubs for t in tname(pb) if t != "publication")
            years = sorted(int(lit[pb]["year"]) for pb in pubs if lit[pb].get("year", "").isdigit())
            pos = [t for t in tname(c) if t != "person"]
            rec = {"class": pos[0] if pos else "person", "position": pos, "n_pubs": len(pubs), "pub_types": dict(ptypes.most_common()),
                   "topics": dict(topics.most_common()), "projects": projs, "years": [years[0], years[-1]] if years else []}
            recs[c] = rec
            lines = ["Type: person"] + ([f"Position: {', '.join(pos)}"] if pos else [])
            lines.append(f"Publications: {len(pubs)}" + (f" ({', '.join(f'{k} x{v}' for k, v in rec['pub_types'].items())})" if ptypes else ""))
            if years:
                lines.append(f"Years: {years[0]} to {years[-1]}")
            if topics:
                lines.append("Topics: " + ", ".join(f"{k} x{v}" for k, v in topics.most_common(15)))
            if projs:
                lines.append("Projects: " + ", ".join(projs[:8]))
            sents[c] = "\n".join(lines)
            rec["groups"] = {"has position": pos, "has publication": sorted(rec["pub_types"]), "is about": [k for k, _ in topics.most_common(10)],
                             "works at project": projs[:8]}
    ids = sorted(recs)
    json.dump({"ids": ids, "label": [label[i] for i in ids], "labels": labs, "recs": recs, "sentences": sents, "class_names": sorted(set(cname.values()))},
              open(os.path.join(out, "individuals.json"), "w", encoding="utf-8"), indent=1)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Hui97/OnT-MiniLM-L12-galen")
    n = sorted(len(tok(sents[i])["input_ids"]) for i in ids)
    print(f"{ds}: {len(T)} triples, {len(classes)} classes, {len(sub)} named subclass axioms; {len(ids)} individuals, "
          f"labels {collections.Counter(label[i] for i in ids)}; tokens median {n[len(n) // 2]}, 90% {n[int(.9 * len(n))]}, max {n[-1]}")
    print("example:\n" + sents[ids[0]])


# ---------------------------------------------------------------- training
def fit(ds, data_dir, out_dir, epochs, batch, in_batch):
    from ont import pipeline
    os.makedirs(os.path.join(out_dir, "data"), exist_ok=True)
    for f in os.listdir(data_dir):
        shutil.copy(os.path.join(data_dir, f), os.path.join(out_dir, "data", f))
    pipeline.fit(owl_path=os.path.join(HERE, "data", ds, "tbox.owl"), output_dir=out_dir, num_epochs=epochs, batch_size=batch,
                 device=None, gradient_checkpointing=True, base_model="Hui97/OnT-MiniLM-L12-galen", select_best_epoch=False,
                 exist_in_batch_negatives=in_batch)


def stage_ont(a):
    out = os.path.join(HERE, "data", a.dataset, "runs", "ont")
    if not os.path.exists(os.path.join(out, "final")):
        fit(a.dataset, os.path.join(HERE, "data", a.dataset, "ont_tbox"), out, a.ont_epochs, a.batch, False)
    print("standard OnT trained:", out)


def kont_data(ds, train_ids, D, fold_dir):
    import merge_datasets as md
    cfg, tb = CFG[ds], os.path.join(HERE, "data", ds, "ont_tbox")
    tbox_type, _, _ = md.fan_out_and_filter_type_rows(read_jsonl(os.path.join(tb, "train.jsonl")))
    type_rows, exist_rows = [], []
    for i in train_ids:
        s, r = D["sentences"][i], D["recs"][i]
        for parent in {cfg["top"], r["class"]}:
            type_rows += [{"child": s, "parent": parent, "negative": [n]} for n in cfg["negatives"]]
        for role, cons in r["groups"].items():
            if role != "has position":
                exist_rows += [{"Concept": s, "role": role, "con": c} for c in cons]
    factor = max(1, round(0.15 / 0.85 * len(type_rows) / max(len(tbox_type), 1)))
    rng = random.Random(0)
    merged = type_rows + tbox_type * factor
    rng.shuffle(merged)
    rng.shuffle(exist_rows)
    os.makedirs(fold_dir, exist_ok=True)
    write_jsonl(os.path.join(fold_dir, "train.jsonl"), merged)
    write_jsonl(os.path.join(fold_dir, "train_exist.jsonl"), exist_rows + read_jsonl(os.path.join(tb, "train_exist.jsonl")))
    for f in ("train_conj.jsonl", "val.json", "concept_names.json", "role_names.json", "role_inverse.json"):
        shutil.copy(os.path.join(tb, f), os.path.join(fold_dir, f))
    return len(merged), len(exist_rows)


def concept_matrix(run, D):
    import numpy as np
    roles = sorted({g for r in D["recs"].values() for g in r["groups"]})
    vocab = sorted({c for r in D["recs"].values() for g in r["groups"].values() for c in g})
    E = encode(run, vocab)
    idx, d = {c: i for i, c in enumerate(vocab)}, E.shape[1]
    X = np.zeros((len(D["ids"]), len(roles) * d), dtype="float32")
    for i, f in enumerate(D["ids"]):
        for j, g in enumerate(roles):
            cs = D["recs"][f]["groups"].get(g, [])
            if cs:
                X[i, j * d:(j + 1) * d] = E[[idx[c] for c in cs]].mean(0)
    return X


def typing_acc(run, sents, true, classes):
    """share of sentences whose true class is ranked first among all class names (OnT's subsumption score)"""
    import torch
    from ont.model import OntologyTransformer
    m = OntologyTransformer.from_pretrained(os.path.join(run, "final"))
    m.hit_model.eval()
    lam = m.best_lambda or 0.0
    with torch.no_grad():
        X = m.encode(sents, batch_size=64, convert_to_tensor=True, show_progress_bar=False).float()
        C = m.encode(classes, batch_size=64, convert_to_tensor=True, show_progress_bar=False).float()
        s = -(m.manifold.dist(X.unsqueeze(1), C.unsqueeze(0)) + lam * (m.manifold.dist0(C).unsqueeze(0) - m.manifold.dist0(X).unsqueeze(1)))
        pred = s.argmax(1).cpu().tolist()
    return sum(classes[p] == t for p, t in zip(pred, true)) / len(true)


def stage_folds(a):
    import numpy as np
    ds = a.dataset
    out = os.path.join(HERE, "data", ds)
    D = json.load(open(os.path.join(out, "individuals.json"), encoding="utf-8"))
    y = np.array(D["label"])
    emb = os.path.join(out, "emb")
    os.makedirs(emb, exist_ok=True)
    sents = [D["sentences"][i] for i in D["ids"]]
    top = [CFG[ds]["top"]] * len(sents)
    classes = D["class_names"]
    tp = os.path.join(out, "typing.json")
    typing = json.load(open(tp)) if os.path.exists(tp) else {"ont": None, "kont": {}}
    if not os.path.exists(os.path.join(emb, "ont_concepts.npy")):
        np.save(os.path.join(emb, "base.npy"), encode_base(sents))
        np.save(os.path.join(emb, "ont_concepts.npy"), concept_matrix(os.path.join(out, "runs", "ont"), D))
        typing["ont"] = typing_acc(os.path.join(out, "runs", "ont"), sents, top, classes)
        json.dump(typing, open(tp, "w"))
    for k, (tr, te) in enumerate(folds(y)):
        f = os.path.join(emb, f"kont_fold{k}.npy")
        if os.path.exists(f):
            continue
        t0 = time.time()
        run = os.path.join(out, "runs", f"kont_fold{k}")
        shutil.rmtree(run, ignore_errors=True)
        n_t, n_e = kont_data(ds, [D["ids"][i] for i in tr], D, os.path.join(out, "folds", f"fold{k}"))
        fit(ds, os.path.join(out, "folds", f"fold{k}"), run, a.kont_epochs, a.batch, True)
        np.save(f, encode(run, sents))
        typing["kont"][str(k)] = typing_acc(run, [sents[i] for i in te], [top[i] for i in te], classes)
        json.dump(typing, open(tp, "w"))
        print(f"fold {k}: K-Ont on {len(tr)} individuals ({n_t} type / {n_e} relation rows), typing held-out "
              f"{typing['kont'][str(k)]:.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
        shutil.rmtree(os.path.join(run, "final"), ignore_errors=True)


# ---------------------------------------------------------------- evaluation
def raw_matrix(D):
    import numpy as np
    R = D["recs"]
    num_keys = sorted({k for r in R.values() for g in ("atoms", "bonds", "structures", "pub_types", "topics") for k in r.get(g, {})})
    cat_keys = sorted({f"{k}={v}" for r in R.values() for k, v in r.get("tests", {}).items()} |
                      {f"proj:{p}" for r in R.values() for p in r.get("projects", [])} |
                      {f"pos:{p}" for r in R.values() for p in r.get("position", [])})
    X = np.zeros((len(D["ids"]), len(num_keys) + len(cat_keys) + 4))
    ni, ci = {k: i for i, k in enumerate(num_keys)}, {k: len(num_keys) + i for i, k in enumerate(cat_keys)}
    for i, f in enumerate(D["ids"]):
        r = R[f]
        for g in ("atoms", "bonds", "structures", "pub_types", "topics"):
            for k, v in r.get(g, {}).items():
                X[i, ni[k]] += np.log1p(v)
        for k in [f"{k}={v}" for k, v in r.get("tests", {}).items()] + [f"proj:{p}" for p in r.get("projects", [])] + \
                 [f"pos:{p}" for p in r.get("position", [])]:
            X[i, ci[k]] = 1
        yrs = r.get("years") or [0, 0]
        X[i, -4:] = [np.log1p(r.get("n_atoms", r.get("n_pubs", 0))), *(r.get("charge") or [0, 0])[:2], yrs[1] - yrs[0]]
    return X


def stage_eval(a):
    import numpy as np
    from scipy.stats import wilcoxon
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    out = os.path.join(HERE, "data", a.dataset)
    D = json.load(open(os.path.join(out, "individuals.json"), encoding="utf-8"))
    y = np.array(D["label"])
    nc = len(set(y.tolist()))
    raw = raw_matrix(D)
    emb = os.path.join(out, "emb")
    base, ont = np.load(os.path.join(emb, "base.npy")), np.load(os.path.join(emb, "ont_concepts.npy"))
    models = {"LogReg": lambda: LogisticRegression(max_iter=5000),
              "RandomForest": lambda: RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=3),
              "SVM": lambda: SVC(probability=True, random_state=0),
              "GradBoost": lambda: HistGradientBoostingClassifier(random_state=0),
              "MLP": lambda: MLPClassifier((64, 64), max_iter=2000, early_stopping=True, random_state=0)}
    sets = ["raw", "raw+ont", "raw+kont", "raw+base", "ont", "kont", "base"]
    res = {m: {s: [] for s in sets} for m in models}
    for k, (tr, te) in enumerate(folds(y)):
        kont = np.load(os.path.join(emb, f"kont_fold{k}.npy"))
        sc = StandardScaler().fit(raw[tr])
        raw_tr, raw_te = sc.transform(raw[tr]), sc.transform(raw[te])

        def pca(E):
            p = PCA(n_components=min(a.pca, len(tr) - 1), random_state=0).fit(E[tr])
            s2 = StandardScaler().fit(p.transform(E[tr]))
            return s2.transform(p.transform(E[tr])), s2.transform(p.transform(E[te]))
        e = {"ont": pca(ont), "kont": pca(kont), "base": pca(base)}
        X = {"raw": (raw_tr, raw_te)}
        for n in ("ont", "kont", "base"):
            X[f"raw+{n}"] = (np.hstack([raw_tr, e[n][0]]), np.hstack([raw_te, e[n][1]]))
            X[n] = e[n]
        for mname, mk in models.items():
            for s in sets:
                Xtr, Xte = X[s]
                prob = mk().fit(Xtr, y[tr]).predict_proba(Xte)
                pred = prob.argmax(1)
                auc = roc_auc_score(y[te], prob[:, 1]) if nc == 2 else roc_auc_score(y[te], prob, multi_class="ovr", average="macro")
                res[mname][s].append({"acc": accuracy_score(y[te], pred), "auc": auc, "f1": f1_score(y[te], pred, average="macro")})
        print(f"fold {k} done", flush=True)
    typing = json.load(open(os.path.join(out, "typing.json")))
    summary = {"dataset": a.dataset, "n": len(y), "classes": nc, "raw_dims": raw.shape[1],
               "distinct_points": {"ont": int(len(np.unique(np.round(ont, 4), axis=0))), "kont": int(len(np.unique(np.round(np.load(os.path.join(emb, "kont_fold0.npy")), 4), axis=0)))},
               "typing_top_class": {"ont": round(typing["ont"], 4), "kont_heldout_mean": round(float(np.mean(list(typing["kont"].values()))), 4)},
               "mean": {}, "paired": {}}
    for m in models:
        summary["mean"][m] = {s: {k: round(float(np.mean([r[k] for r in res[m][s]])), 4) for k in ("acc", "auc", "f1")} for s in sets}
        summary["paired"][m] = {}
        for x, ref in (("kont", "ont"), ("kont", "base"), ("raw+kont", "raw+ont"), ("raw+kont", "raw")):
            row = {}
            for k in ("acc", "auc"):
                d = np.array([r1[k] - r2[k] for r1, r2 in zip(res[m][x], res[m][ref])])
                row[k] = {"diff": round(float(d.mean()), 4), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                          "p": round(float(wilcoxon(d).pvalue), 4) if np.any(d != 0) else 1.0}
            summary["paired"][m][f"{x} - {ref}"] = row
    json.dump({"summary": summary, "folds": res}, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CFG))
    ap.add_argument("--stage", required=True, choices=["prep", "ont", "folds", "eval"])
    ap.add_argument("--ont-epochs", type=int, default=20)
    ap.add_argument("--kont-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pca", type=int, default=16)
    a = ap.parse_args()
    {"prep": stage_prep, "ont": stage_ont, "folds": stage_folds, "eval": stage_eval}[a.stage](a)
