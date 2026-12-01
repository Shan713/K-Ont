"""Hyperbolic correctness benchmark (Step 79): K-Ont vs hyperbolic baselines only, on large mixed-domain data.

Datasets (new, public, not built by us)
  dbpedia  DBpedia ontology classes (Thing > 9 > 70 > 219 classes) with Wikipedia-abstract individuals across
           people, places, species, works, events, organisations, devices ... (DeveloperOats/DBPedia_Classes on
           HuggingFace, 337k entities). Sample: 60 training individuals per class, 20 held-out per class; 22 of the 219
           leaf classes get NO training individuals at all (unseen-class test).
  wordnet  WordNet 3.0 noun hierarchy (82k synsets) with its instance nouns (people, places, works ... linked by
           instance_hypernym) as individuals, described by their gloss. 80/20 split of the instances.

Models (all in a Poincare ball; no Euclidean model is compared)
  ont0     OnT-MiniLM-L12-galen as released (start model of K-Ont, never saw these data)
  hit0     HiT-MiniLM-L12-WordNetNoun as released (Hierarchy Transformer, NeurIPS 2024)
  ont      OnT trained on the dataset's TBox only (the published method)
  hit      HiT model trained further on the dataset's TBox only
  kont     K-Ont: TBox + training individuals as sentences (3 seeds)
  poinc    Poincare embeddings (Nickel & Kiela 2017) of the graph TBox + training individuals (transductive: it has
           no vector for a held-out individual, so it is scored only on the structure it was given)

Checks (each model's own manifold, distance d, distance from origin d0, OnT/HiT subsumption score)
  typing     held-out individual -> best class at each level (top-1, MRR over leaf classes); unseen-class individuals
  consistent predicted leaf, its parent and grandparent agree with the predicted level-2 / level-1 classes
  subsumption  individual-is-a-class pairs (all ancestors) vs hard (sibling) and random negatives, F1 at the
             threshold tuned on validation individuals (HiT's protocol)
  order      child farther from the origin than parent: TBox axioms and individual -> its class
  depth      Spearman(level, d0) over classes and held-out individuals
  neighbours 10 nearest held-out individuals share the top / leaf class (vs chance)
  faithful   graph edges reconstructed from distances (mean average precision, Nickel & Kiela protocol) on the
             TBox + held-out individual edges; Spearman(shortest path, d)

    .venv/Scripts/python.exe bench/hyper_bench.py --dataset dbpedia --stage prep
    .venv/Scripts/python.exe -m tbox.prepare --owl data/dbpedia/tbox.owl --out-dir data/dbpedia/ont_tbox
    .venv/Scripts/python.exe bench/hyper_bench.py --dataset dbpedia --stage train --model ont|hit|kont [--seed N]
    .venv/Scripts/python.exe bench/hyper_bench.py --dataset dbpedia --stage poinc
    .venv/Scripts/python.exe bench/hyper_bench.py --dataset dbpedia --stage eval
"""
import argparse
import collections
import json
import math
import os
import random
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ONT_MAX_SEQ", "128")
sys.path.insert(0, os.path.join(HERE, "OnT"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "malware"))
from build_tbox import words  # noqa: E402

ONT0 = "Hui97/OnT-MiniLM-L12-galen"
HIT0 = os.path.join(HERE, "data", "hit_ref", "HiT-MiniLM-L12-WordNetNoun")
MAX_WORDS = 60


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")   # ASCII-escaped: OnT's loader opens files in the Windows default codepage


def clip(t, n=MAX_WORDS):
    w = re.sub(r"\s+", " ", t).strip().split(" ")
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def write_owl(path, ns, labels, parents):
    """labels: id -> text label; parents: id -> list of parent ids"""
    x = ['<?xml version="1.0"?>', '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
         'xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" xmlns:owl="http://www.w3.org/2002/07/owl#">',
         f'<owl:Ontology rdf:about="{ns.rstrip("#")}"/>']
    for c in sorted(labels):
        x.append(f'<owl:Class rdf:about="{ns}{esc(c)}"><rdfs:label xml:lang="en">{esc(labels[c])}</rdfs:label>')
        x += [f'  <rdfs:subClassOf rdf:resource="{ns}{esc(p)}"/>' for p in parents.get(c, [])]
        x.append("</owl:Class>")
    x.append("</rdf:RDF>")
    open(path, "w", encoding="utf-8").write("\n".join(x))


# ---------------------------------------------------------------- prep
def prep_dbpedia(a):
    import pandas as pd
    out = os.path.join(HERE, "data", "dbpedia")
    rng = random.Random(0)
    D = {s: pd.read_csv(os.path.join(out, "download", f"DBPEDIA_{s}.csv")) for s in ("train", "val", "test")}
    tr = D["train"]
    par = {}
    for l1, l2, l3 in tr[["l1", "l2", "l3"]].drop_duplicates().itertuples(index=False):
        par[l2], par[l3] = l1, l2
    level = {c: 1 for c in tr.l1.unique()}
    level.update({c: 2 for c in tr.l2.unique()})
    level.update({c: 3 for c in tr.l3.unique()})
    labels = {c: words(c) for c in level}
    assert len(set(labels.values())) == len(labels), "label collision"
    write_owl(os.path.join(out, "tbox.owl"), "http://dbpedia.org/ontology/", labels, {c: [p] for c, p in par.items()})
    # unseen leaf classes: 10% of the leaves whose parent has >= 3 leaves (the parent keeps seen siblings)
    kids = collections.defaultdict(list)
    for c, p in par.items():
        if level[c] == 3:
            kids[p].append(c)
    cand = sorted(c for p, cs in kids.items() if len(cs) >= 3 for c in cs)
    unseen = sorted(rng.sample(cand, 22))
    inds, seen_name = {}, set()

    def take(split, per, classes, tag):
        df = D[split]
        for c in classes:
            sub = df[df.l3 == c]
            idx = rng.sample(range(len(sub)), min(per, len(sub)))
            for j in idx:
                r = sub.iloc[j]
                s = clip(r.text)
                if s in seen_name:
                    continue
                seen_name.add(s)
                inds[f"{tag}{len(inds)}"] = {"sentence": s, "classes": [r.l1, r.l2, r.l3], "split": tag}
    leaves = sorted(c for c in level if level[c] == 3)
    seen = [c for c in leaves if c not in unseen]
    take("train", a.per_class, seen, "train")
    take("val", 5, leaves, "val")
    take("test", 20, seen, "test")
    take("test", 20, unseen, "unseen")
    json.dump({"labels": labels, "parent": par, "level": level, "unseen": unseen, "individuals": inds},
              open(os.path.join(out, "data.json"), "w", encoding="utf-8"), indent=0)
    cnt = collections.Counter(v["split"] for v in inds.values())
    print(f"dbpedia: {len(level)} classes ({collections.Counter(level.values())}), {len(par)} subclass axioms; individuals {dict(cnt)}")
    print("example:", next(iter(inds.values())))


def prep_wordnet(a):
    import nltk
    nltk.data.path.insert(0, os.path.join(HERE, "data", "wordnet", "nltk_data"))
    from nltk.corpus import wordnet as wn
    out = os.path.join(HERE, "data", "wordnet")
    rng = random.Random(0)
    nouns = list(wn.all_synsets("n"))
    inst = [s for s in nouns if s.instance_hypernyms()]
    cls = [s for s in nouns if not s.instance_hypernyms()]

    def name(s):
        return s.lemmas()[0].name().replace("_", " ")
    # class label = first lemma; disambiguate duplicates with the synset's sense ("bank (n.01)")
    first = collections.Counter(name(s) for s in cls)
    labels = {s.name(): (name(s) if first[name(s)] == 1 else f"{name(s)} ({s.name().split('.', 1)[1]})") for s in cls}
    parents = {s.name(): [h.name() for h in s.hypernyms() if h.name() in labels] for s in cls}
    depth = {}

    def dep(n):
        if n not in depth:
            ps = parents[n]
            depth[n] = 1 + (min(dep(p) for p in ps) if ps else 0)
        return depth[n]
    sys.setrecursionlimit(10000)
    for n in labels:
        dep(n)
    write_owl(os.path.join(out, "tbox.owl"), "http://wordnet-rdf.princeton.edu/wn30/", labels, parents)
    rng.shuffle(inst)
    k = int(0.8 * len(inst))
    inds = {}
    for i, s in enumerate(inst):
        ps = [h.name() for h in s.instance_hypernyms() if h.name() in labels]
        if not ps:
            continue
        tag = "train" if i < k else ("val" if i < k + 300 else "test")
        inds[s.name()] = {"sentence": f"{name(s)}: {s.definition()}", "classes": ps, "split": tag}
    json.dump({"labels": labels, "parents": parents, "depth": depth, "individuals": inds},
              open(os.path.join(out, "data.json"), "w", encoding="utf-8"), indent=0)
    cnt = collections.Counter(v["split"] for v in inds.values())
    print(f"wordnet: {len(labels)} classes, {sum(map(len, parents.values()))} subclass axioms, max depth {max(depth.values())}; "
          f"individuals {dict(cnt)}")
    print("example:", next(iter(inds.items())))


# ---------------------------------------------------------------- shared structure
def load(ds):
    D = json.load(open(os.path.join(HERE, "data", ds, "data.json"), encoding="utf-8"))
    if "parent" in D:
        D["parents"] = {c: [D["parent"][c]] if c in D["parent"] else [] for c in D["labels"]}
        D["depth"] = D["level"]
        for v in D["individuals"].values():   # direct class only (the leaf); ancestors come from the TBox
            v["classes"] = [v["classes"][-1]]
    kids = collections.defaultdict(list)
    for c, ps in D["parents"].items():
        for p in ps:
            kids[p].append(c)
    D["kids"] = kids
    return D


def ancestors(D, c, k=99):
    """class c and its ancestors up to k levels, nearest first (BFS)"""
    out, front, seen = [], [c], {c}
    for _ in range(k + 1):
        out += front
        nxt = []
        for x in front:
            for p in D["parents"].get(x, []):
                if p not in seen:
                    seen.add(p)
                    nxt.append(p)
        front = nxt
        if not front:
            break
    return out


def topclass(D, c, ds):
    """the coarse branch an individual falls in: DBpedia's 9 top classes; WordNet's depth-4 ancestor (first-parent path)"""
    want = 1 if ds == "dbpedia" else 4
    while D["depth"][c] > want and D["parents"].get(c):
        c = min(D["parents"][c], key=lambda p: D["depth"][p])
    return c


def ind_chain(D, ind, k):
    """an individual's classes: its direct classes and their ancestors up to k levels"""
    out = []
    for c in ind["classes"]:
        for x in ancestors(D, c, k):
            if x not in out:
                out.append(x)
    return out


def type_rows(D, ids, rng, k):
    L, allc = D["labels"], sorted(D["labels"])
    by_depth = collections.defaultdict(list)
    for c in allc:
        by_depth[D["depth"][c]].append(c)
    rows = []
    for i in ids:
        ind = D["individuals"][i]
        chain = ind_chain(D, ind, k)
        cs = set(chain)
        for c in chain:
            sib = [s for p in D["parents"].get(c, []) for s in D["kids"][p] if s not in cs]
            if not sib:
                sib = [s for s in by_depth[D["depth"][c]] if s not in cs]
            rnd = rng.choice(allc)
            while rnd in cs:
                rnd = rng.choice(allc)
            for n in (rng.choice(sib), rnd):
                rows.append({"child": ind["sentence"], "parent": L[c], "negative": [L[n]]})
    return rows


def fan_tbox(ds):
    from merge_datasets import fan_out_and_filter_type_rows
    rows, _, _ = fan_out_and_filter_type_rows(read_jsonl(os.path.join(HERE, "data", ds, "ont_tbox", "train.jsonl")))
    return rows


CHAIN = {"dbpedia": 2, "wordnet": 2}   # an individual is typed under its class, parent and grandparent


def stage_train(a):
    from ont import pipeline
    ds, tb = a.dataset, os.path.join(HERE, "data", a.dataset, "ont_tbox")
    name = a.model if a.model != "kont" else f"kont_s{a.seed}"
    out = os.path.join(HERE, "data", ds, "runs", name)
    if os.path.exists(os.path.join(out, "final")):
        print("exists:", out)
        return
    shutil.rmtree(out, ignore_errors=True)
    dd = os.path.join(out, "data")
    os.makedirs(dd)
    rng = random.Random(a.seed)
    tbox = fan_tbox(ds)
    if a.model == "kont":
        D = load(ds)
        ids = sorted(i for i, v in D["individuals"].items() if v["split"] == "train")
        rows = type_rows(D, ids, rng, CHAIN[ds])
        if ds == "wordnet":   # 82k-class TBox: replay a 15% share sampled from it
            rows += rng.sample(tbox, min(len(tbox), round(0.15 / 0.85 * len(rows))))
        else:                 # small TBox: repeat it up to a 15% share
            rows += tbox * max(1, round(0.15 / 0.85 * len(rows) / len(tbox)))
        base, epochs = ONT0 if ds == "dbpedia" else HIT0, a.epochs
    else:
        rows = tbox
        if ds == "wordnet":   # 76k axioms x 10 negatives: keep 3 negatives per axiom (run with --tbox-epochs 1)
            per = collections.defaultdict(list)
            for r in rows:
                per[(r["child"], r["parent"])].append(r)
            rows = [x for v in per.values() for x in rng.sample(v, min(3, len(v)))]
        base, epochs = (ONT0 if a.model == "ont" else HIT0), a.tbox_epochs
    rng.shuffle(rows)
    write_jsonl(os.path.join(dd, "train.jsonl"), rows)
    for f in ("train_exist.jsonl", "train_conj.jsonl", "val.json", "concept_names.json", "role_names.json", "role_inverse.json"):
        shutil.copy(os.path.join(tb, f), os.path.join(dd, f))
    t0 = time.time()
    print(f"{ds} {name}: {len(rows)} rows, base {os.path.basename(base)}, {epochs} epochs", flush=True)
    pipeline.fit(owl_path=os.path.join(HERE, "data", ds, "tbox.owl"), output_dir=out, num_epochs=epochs, batch_size=a.batch,
                 gradient_checkpointing=True, base_model=base, select_best_epoch=False, seed=8888 + a.seed)
    for d in os.listdir(out):
        if d.startswith("checkpoint"):
            shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    print(f"trained {name} in {(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- Poincare embeddings (Nickel & Kiela 2017)
def stage_poinc(a):
    """Transitive-closure is-a graph of the TBox + training individuals, embedded in a 32-d Poincare ball (c = 1)
    with N&K's softmax-over-negatives loss and Riemannian Adam. Has no vector for a held-out individual."""
    import geoopt
    import numpy as np
    import torch
    ds = a.dataset
    D = load(ds)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    nodes = sorted(D["labels"]) + sorted(i for i, v in D["individuals"].items() if v["split"] == "train")
    ix = {n: k for k, n in enumerate(nodes)}
    edges = set()
    for c in D["labels"]:
        for x in ancestors(D, c)[1:]:
            edges.add((ix[c], ix[x]))
    for i, v in D["individuals"].items():
        if v["split"] == "train":
            for x in ind_chain(D, v, 99):
                edges.add((ix[i], ix[x]))
    E = torch.tensor(sorted(edges), device="cuda")
    pos = collections.defaultdict(set)
    for u, w in edges:
        pos[u].add(w)
        pos[w].add(u)
    ball = geoopt.PoincareBall(c=1.0)
    n, dim, nneg = len(nodes), 32, 50
    emb = geoopt.ManifoldParameter(ball.expmap0(torch.randn(n, dim, device="cuda") * 1e-3), manifold=ball)
    opt = geoopt.optim.RiemannianAdam([emb], lr=0.01, stabilize=10)
    bs, epochs = 4096, a.poinc_epochs
    t0 = time.time()
    for ep in range(epochs):
        lr = 0.001 if ep < 10 else 0.01            # burn-in (N&K): small steps first
        for g in opt.param_groups:
            g["lr"] = lr
        perm = torch.randperm(len(E), device="cuda")
        tot = 0.0
        for s in range(0, len(E), bs):
            b = E[perm[s:s + bs]]
            neg = torch.randint(0, n, (len(b), nneg), device="cuda")
            cand = torch.cat([b[:, 1:], neg], 1)
            d = ball.dist(emb[b[:, :1]], emb[cand])
            loss = torch.nn.functional.cross_entropy(-d, torch.zeros(len(b), dtype=torch.long, device="cuda"))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep}: loss {tot / len(E):.4f} ({time.time() - t0:.0f}s)", flush=True)
    out = os.path.join(HERE, "data", ds, "runs", f"poinc_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "emb.npy"), emb.detach().cpu().numpy())
    json.dump(nodes, open(os.path.join(out, "nodes.json"), "w"))
    print(f"Poincare: {n} nodes, {len(E)} closure edges, {epochs} epochs, {(time.time() - t0) / 60:.1f} min")


def stage_kge(a):
    """MuRP / RotH (bench/kge.py) on the same graph the Poincare baseline gets, as KG triples: direct subClassOf
    axioms and training individual -> its classes (type), plus inverses. 32-d. Lookup table: no held-out vectors."""
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(HERE, "bench"))
    import kge
    ds = a.dataset
    D = load(ds)
    nodes = sorted(D["labels"]) + sorted(i for i, v in D["individuals"].items() if v["split"] == "train")
    ix = {n: k for k, n in enumerate(nodes)}
    tri = set()
    for c in D["labels"]:
        for p in D["parents"].get(c, []):
            tri.add((ix[c], 0, ix[p]))
    for i, v in D["individuals"].items():
        if v["split"] == "train":
            for c in v["classes"]:
                tri.add((ix[i], 1, ix[c]))
    T = torch.tensor(sorted(tri))
    T = torch.cat([T, T[:, [2, 1, 0]] + torch.tensor([0, 2, 0])])   # inverse relations 2, 3
    t0 = time.time()
    m = kge.train(a.model, T, len(nodes), 4, dim=32, epochs=a.kge_epochs, seed=a.seed,
                  log=lambda s: print(s, flush=True))
    pts, c = m.points(0)   # entity points on the subClassOf ball
    out = os.path.join(HERE, "data", ds, "runs", f"{a.model}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "emb.npy"), pts.cpu().numpy())
    json.dump(nodes, open(os.path.join(out, "nodes.json"), "w"))
    json.dump({"c": c, "triples": len(T), "epochs": a.kge_epochs}, open(os.path.join(out, "meta.json"), "w"))
    print(f"{a.model}: {len(nodes)} entities, {len(T)} triples, c={c:.3f}, {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- evaluation
class Emb:
    """a model's points on its Poincare ball: classes by label, individuals by sentence (LM models) or lookup"""

    def __init__(self, ds, key):
        import torch
        self.key, self.lam = key, 0.0
        if key.startswith(("poinc", "murp", "roth")):
            import geoopt
            import numpy as np
            out = os.path.join(HERE, "data", ds, "runs", key)
            meta = os.path.join(out, "meta.json")
            self.ball = geoopt.PoincareBall(c=json.load(open(meta))["c"] if os.path.exists(meta) else 1.0)
            self.table = torch.tensor(np.load(os.path.join(out, "emb.npy")), device="cuda")
            self.ix = {n: k for k, n in enumerate(json.load(open(os.path.join(out, "nodes.json"))))}
            self.lm = False
            return
        from ont.hit import HierarchyTransformer
        from ont.model import OntologyTransformer
        if key in ("ont0", "hit0"):
            m = HierarchyTransformer.from_pretrained(ONT0 if key == "ont0" else HIT0)
            self.model, self.ball = m, m.manifold
        else:
            m = OntologyTransformer.from_pretrained(os.path.join(HERE, "data", ds, "runs", key, "final"))
            m.hit_model.eval()
            self.model, self.ball = m, m.manifold
        self.lm = True

    def text(self, texts):
        import torch
        with torch.no_grad():
            return self.model.encode(list(texts), batch_size=128, convert_to_tensor=True, show_progress_bar=False).float()

    def nodes(self, ids):
        return self.table[[self.ix[i] for i in ids]]

    def dist(self, X, Y, chunk=2048):
        """pairwise Poincare distance, closed form via norms and a matrix product (no |X| x |Y| x dim tensor):
        d = arcosh(1 + 2c|x-y|^2 / ((1-c|x|^2)(1-c|y|^2))) / sqrt(c); identical to geoopt's ball.dist"""
        import torch
        c = float(self.ball.c)
        if not getattr(self, "lm", True):   # Poincare baseline (32-d, c = 1): geoopt's own distance, as in training
            return torch.cat([self.ball.dist(X[s:s + 256].unsqueeze(1), Y.unsqueeze(0)) for s in range(0, len(X), 256)])
        Y = Y.double()
        ny = (Y * Y).sum(1)
        out = []
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk].double()
            nx = (x * x).sum(1)
            sq = (nx.unsqueeze(1) + ny.unsqueeze(0) - 2 * x @ Y.T).clamp_min(0)
            den = (1 - c * nx).clamp_min(1e-15).unsqueeze(1) * (1 - c * ny).clamp_min(1e-15).unsqueeze(0)
            out.append((torch.acosh((1 + 2 * c * sq / den).clamp_min(1.0)) / c ** 0.5).float())
        return torch.cat(out)

    def score(self, X, Y, lam):
        """OnT / HiT subsumption score of x is-a y"""
        return -(self.dist(X, Y) + lam * (self.ball.dist0(Y).unsqueeze(0) - self.ball.dist0(X).unsqueeze(1)))


def boot(vals, n=1000, seed=0):
    import numpy as np
    v = np.asarray(vals, dtype=float)
    r = np.random.default_rng(seed)
    m = [v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(v.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def spearman(x, y):
    from scipy.stats import spearmanr
    return round(float(spearmanr(x, y).correlation), 4)


def recon_map(em, P, adj, rows):
    """Nickel & Kiela reconstruction: for each row node, rank all nodes by distance; mean average precision of its
    graph neighbours. P: points of all nodes, adj: node -> set of neighbour indices"""
    import torch
    aps = []
    for s in range(0, len(rows), 256):
        r = rows[s:s + 256]
        Dm = em.dist(P[r], P)
        for k, u in enumerate(r):
            nb = sorted(adj[u])
            if not nb:
                continue
            d = Dm[k].clone()
            d[u] = float("inf")
            dn = torch.sort(d[nb]).values
            rank = torch.searchsorted(torch.sort(d).values, dn, right=True).float()
            prec = torch.arange(1, len(nb) + 1, device=d.device).float() / rank
            aps.append(prec.mean().item())
    return aps


def path_spearman(em, P, adj, n_src=150, per=150, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    N = len(adj)
    xs, ys = [], []
    for u in rng.choice(N, min(n_src, N), replace=False):
        dist = {u: 0}
        q = collections.deque([u])
        while q:
            x = q.popleft()
            for y in adj[x]:
                if y not in dist:
                    dist[y] = dist[x] + 1
                    q.append(y)
        tg = rng.choice(list(dist), min(per, len(dist)), replace=False)
        tg = [t for t in tg if t != u]
        d = em.dist(P[[u]], P[tg])[0].cpu().numpy()
        xs += [dist[t] for t in tg]
        ys += d.tolist()
    return spearman(xs, ys)


def eval_model(ds, key, D, a):
    import numpy as np
    import torch
    em = Emb(ds, key)
    L = D["labels"]
    classes = sorted(L)
    cix = {c: k for k, c in enumerate(classes)}
    depth = np.array([D["depth"][c] for c in classes])
    C = em.text([L[c] for c in classes]) if em.lm else em.nodes(classes)
    split = lambda s: sorted(i for i, v in D["individuals"].items() if v["split"] == s)
    res = {"model": key}
    # TBox order (all models) and depth of classes
    ax = [(cix[c], cix[p]) for c in classes for p in D["parents"].get(c, [])]
    d0c = em.ball.dist0(C).cpu().numpy()
    res["order_tbox"] = boot([d0c[c] > d0c[p] for c, p in ax])
    res["depth_mean_d0_classes"] = {int(k): round(float(d0c[depth == k].mean()), 3) for k in sorted(set(depth.tolist()))[:6]}
    # seen graph: TBox + training individuals (what the Poincare baseline was given)
    tr = split("train")
    rng = random.Random(0)
    tr_s = rng.sample(tr, min(len(tr), 3000))
    Xtr = em.text([D["individuals"][i]["sentence"] for i in tr_s]) if em.lm else em.nodes(tr_s)

    def graph(ind_ids, X):
        P = torch.cat([C, X])
        adj = [set() for _ in range(len(P))]
        for c, p in ax:
            adj[c].add(p)
            adj[p].add(c)
        for k, i in enumerate(ind_ids):
            for c in D["individuals"][i]["classes"]:
                adj[len(C) + k].add(cix[c])
                adj[cix[c]].add(len(C) + k)
        rows = list(range(len(P)))
        if len(rows) > 8000:   # WordNet: all individuals + a sample of classes as query rows
            rows = sorted(random.Random(1).sample(range(len(C)), 5000)) + list(range(len(C), len(P)))
        return P, adj, rows
    P, adj, rows = graph(tr_s, Xtr)
    res["seen_graph_MAP"] = boot(recon_map(em, P, adj, rows))
    res["seen_graph_path_spearman"] = path_spearman(em, P, adj)
    d0t = em.ball.dist0(Xtr).cpu().numpy()
    res["order_train_individuals"] = boot([d0t[k] > d0c[cix[c]] for k, i in enumerate(tr_s) for c in D["individuals"][i]["classes"]])
    if not em.lm:
        return res
    # lambda for the subsumption score: tuned on validation individuals (leaf typing), same grid for every model
    va = split("val")
    Xva = em.text([D["individuals"][i]["sentence"] for i in va])
    leafset = [cix[c] for c in classes if depth[cix[c]] == depth.max()] if ds == "dbpedia" else list(range(len(classes)))
    leafset_t = torch.tensor(leafset, device=C.device)

    def leaf_rank(X, ids, lam):
        S = em.score(X, C[leafset_t], lam)
        out = []
        for k, i in enumerate(ids):
            true = [leafset.index(cix[D["individuals"][i]["classes"][0]])] if ds == "dbpedia" else \
                   [cix[c] for c in D["individuals"][i]["classes"]]
            best = S[k, true].max()
            out.append(int((S[k] > best).sum().item()) + 1)
        return out
    grid = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
    lam = max(grid, key=lambda g: np.mean([r == 1 for r in leaf_rank(Xva, va, g)]))
    res["lambda"] = lam
    ev = {"test": split("test")}
    if "unseen" in {v["split"] for v in D["individuals"].values()}:
        ev["unseen"] = split("unseen")
    for name, ids in ev.items():
        X = em.text([D["individuals"][i]["sentence"] for i in ids])
        rk = leaf_rank(X, ids, lam)
        r = {"n": len(ids), "leaf_top1": boot([x == 1 for x in rk]), "leaf_hits10": boot([x <= 10 for x in rk]),
             "leaf_MRR": boot([1 / x for x in rk]), "_top1": [int(x == 1) for x in rk]}
        if ds == "dbpedia":
            S = em.score(X, C, lam)
            pred = {}
            for lv in (1, 2, 3):
                m = torch.tensor(depth == lv, device=C.device)
                Sl = S.masked_fill(~m.unsqueeze(0), -1e9)
                pred[lv] = [classes[j] for j in Sl.argmax(1).tolist()]
                r[f"level{lv}_top1"] = boot([pred[lv][k] == ancestors(D, D["individuals"][i]["classes"][0])[3 - lv] for k, i in enumerate(ids)])
            par = D["parent"]
            r["consistent"] = boot([par[pred[3][k]] == pred[2][k] and par[pred[2][k]] == pred[1][k] for k in range(len(ids))])
        if name == "test":
            d0x = em.ball.dist0(X).cpu().numpy()
            r["order_individuals"] = boot([d0x[k] > d0c[cix[c]] for k, i in enumerate(ids) for c in D["individuals"][i]["classes"]])
            ind_depth = [1 + max(D["depth"][c] for c in D["individuals"][i]["classes"]) for i in ids]
            r["depth_spearman"] = spearman(list(depth) + ind_depth, list(d0c) + list(d0x))
            r["mean_d0_individuals"] = round(float(d0x.mean()), 3)
            # neighbours among held-out individuals
            Dm = em.dist(X, X)
            Dm.fill_diagonal_(float("inf"))
            nn = Dm.topk(10, largest=False).indices.cpu().numpy()
            leaf = [D["individuals"][i]["classes"][-1] for i in ids]
            top = [topclass(D, D["individuals"][i]["classes"][0], ds) for i in ids]
            r["nn10_same_leaf"] = boot([np.mean([leaf[j] == leaf[k] for j in nn[k]]) for k in range(len(ids))])
            r["nn10_same_top"] = boot([np.mean([top[j] == top[k] for j in nn[k]]) for k in range(len(ids))])
            cnt, ct = collections.Counter(leaf), collections.Counter(top)
            r["chance_same_leaf"] = round(sum((v / len(ids)) ** 2 for v in cnt.values()), 4)
            r["chance_same_top"] = round(sum((v / len(ids)) ** 2 for v in ct.values()), 4)
            # held-out graph: TBox + held-out individuals
            P2, adj2, rows2 = graph(ids, X)
            r["heldout_graph_MAP"] = boot(recon_map(em, P2, adj2, rows2))
            r["heldout_graph_path_spearman"] = path_spearman(em, P2, adj2)
        res[name] = r
    # subsumption pairs (HiT protocol): all ancestors (up to grandparent) vs 1 sibling + 4 random per positive
    def pairs(ids, seed):
        g = random.Random(seed)
        out = []
        for k, i in enumerate(ids):
            chain = ind_chain(D, D["individuals"][i], CHAIN[ds])
            cs = set(chain)
            for c in chain:
                out.append((k, cix[c], 1))
                sib = [s for p in D["parents"].get(c, []) for s in D["kids"][p] if s not in cs]
                negs = ([g.choice(sib)] if sib else []) + [x for x in g.sample(classes, 8) if x not in cs][:4]
                out += [(k, cix[x], 0) for x in negs]
        return out

    def pair_scores(X, pr):
        k = torch.tensor([p[0] for p in pr], device=C.device)
        c = torch.tensor([p[1] for p in pr], device=C.device)
        return (-(em.ball.dist(X[k], C[c]) + lam * (em.ball.dist0(C[c]) - em.ball.dist0(X[k])))).cpu().numpy(), np.array([p[2] for p in pr])
    sv, yv = pair_scores(Xva, pairs(va, 1))
    best = max(np.unique(np.round(sv, 3)), key=lambda t: f1(yv, sv >= t))
    te = ev["test"]
    Xte = em.text([D["individuals"][i]["sentence"] for i in te])
    st, yt = pair_scores(Xte, pairs(te, 2))
    pr = st >= best
    res["subsumption"] = {"F1": round(f1(yt, pr), 4), "precision": round(float((pr & (yt == 1)).sum() / max(pr.sum(), 1)), 4),
                          "recall": round(float((pr & (yt == 1)).sum() / (yt == 1).sum()), 4), "pairs": int(len(yt))}
    del em
    torch.cuda.empty_cache()
    return res


def f1(y, p):
    import numpy as np
    tp = float(((p == 1) & (y == 1)).sum())
    return 2 * tp / max(float(p.sum() + (y == 1).sum()), 1.0)


def stage_eval(a):
    import numpy as np
    ds = a.dataset
    D = load(ds)
    out = os.path.join(HERE, "data", ds, "hyper_eval.json")
    R = json.load(open(out)) if os.path.exists(out) else {}
    runs = os.path.join(HERE, "data", ds, "runs")
    keys = ["ont0", "hit0"] + [k for k in ("ont", "hit") if os.path.exists(os.path.join(runs, k, "final"))] + \
           sorted(k for k in os.listdir(runs) if k.startswith("kont_s") and os.path.exists(os.path.join(runs, k, "final"))) + \
           sorted(k for k in os.listdir(runs) if k.startswith(("poinc_s", "murp_s", "roth_s")))
    for k in keys:
        if k in R and not a.redo:
            continue
        t0 = time.time()
        R[k] = eval_model(ds, k, D, a)
        print(f"{k}: {(time.time() - t0) / 60:.1f} min", json.dumps({x: y for x, y in R[k].items() if x not in ("test", "unseen")}), flush=True)
        json.dump(R, open(out, "w"), indent=1)
    # paired bootstrap: K-Ont seed 0 vs every other LM model, held-out leaf top-1
    ref = "kont_s0"
    if ref in R:
        R["paired_leaf_top1"] = {}
        rng = np.random.default_rng(0)
        for split in ("test", "unseen"):
            if split not in R[ref]:
                continue
            a0 = np.array(R[ref][split]["_top1"])
            for k in keys:
                if k == ref or split not in R.get(k, {}):
                    continue
                d = a0 - np.array(R[k][split]["_top1"])
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                R["paired_leaf_top1"][f"{split}: {ref} - {k}"] = [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4),
                                                                   round(float(np.percentile(bs, 97.5)), 4)]
        json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R.get("paired_leaf_top1", {}), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["dbpedia", "wordnet"])
    ap.add_argument("--stage", required=True, choices=["prep", "train", "poinc", "kge", "eval"])
    ap.add_argument("--model", choices=["ont", "hit", "kont", "murp", "roth"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tbox-epochs", type=float, default=20)
    ap.add_argument("--poinc-epochs", type=int, default=1000)
    ap.add_argument("--kge-epochs", type=int, default=200)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.stage == "prep":
        {"dbpedia": prep_dbpedia, "wordnet": prep_wordnet}[a.dataset](a)
    elif a.stage == "train":
        stage_train(a)
    elif a.stage == "poinc":
        stage_poinc(a)
    elif a.stage == "kge":
        stage_kge(a)
    else:
        stage_eval(a)
