"""Experiment A, paper tables: (1) K-Ont (final recipe, kanc) against every baseline family on the 17 test sets,
best-of-family with paired bootstrap; (2) coverage (how many of the 17 sets each method can answer at all);
(3) the hyperbolic-vs-Euclidean decision test at matched start, rows, loss and steps. Writes data/expA/paper_tables.md
and data/expA/paper_tables.json.

    .venv/Scripts/python.exe expA/paper_tables.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "expA")
DSS = ("dbpedia", "wordnet", "aifb", "mutag", "battery")
MODE = {"ont0": "desc", "ont": "desc", "bx": "name", "kont": "desc", "kanc": "desc", "hit": "desc", "bienc": "desc",
        "sbert": "desc", "rgcn": "name", "sage": "desc", "joie": "name", "transe": "name", "rotate": "name",
        "complex": "name", "compgcn": "name", "gat": "desc", "hyp_sb": "desc", "euc_ont": "desc", "hyp_ont": "desc",
        "hyp32": "desc", "euc32": "desc"}
FAM = {"OnT family": ["ont0", "ont", "bx"],
       "KG embeddings": ["transe", "rotate", "complex"],
       "Graph neural networks": ["rgcn", "compgcn", "joie", "sage", "gat"],
       "SBERT zero-shot": ["sbert"],
       "Trained on K-Ont's rows": ["hit", "bienc"]}
GEO = [("hyp_sb", "bienc", "SBERT start, 384-d"), ("hyp_ont", "euc_ont", "OnT start, 384-d"),
       ("hyp32", "euc32", "SBERT start, 32-d")]


def runs(R, arm):
    return [k for k in R if k == arm] if arm == "ont0" else sorted(k for k in R if k.startswith(arm + "_s"))


def rr(R, arm, key):
    m = MODE[arm]
    ks = [k for k in runs(R, arm) if key in R[k].get(m, {}) and "_rr" in R[k][m][key]]
    return np.array([R[k][m][key]["_rr"] for k in ks]).mean(0) if ks else None


def boot(d, n=2000, seed=0):
    g = np.random.default_rng(seed)
    b = [d[g.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def verdict(lo, hi):
    return "win" if lo > 0 else ("loss" if hi < 0 else "tie")


def main():
    md, J = ["# Experiment A: paper tables", ""], {"sets": [], "geometry": []}
    allm = [a for f in FAM.values() for a in f]
    cover = {a: 0 for a in ["kanc"] + allm}
    tally = {f: {"win": 0, "tie": 0, "loss": 0, "n/a": 0} for f in FAM}
    indep = [a for f, v in FAM.items() if f != "Trained on K-Ont's rows" for a in v]
    tally["All baselines not trained on K-Ont's rows"] = {"win": 0, "tie": 0, "loss": 0, "n/a": 0}
    tally["All baselines"] = {"win": 0, "tie": 0, "loss": 0, "n/a": 0}
    gtally = {g[2]: {"win": 0, "tie": 0, "loss": 0} for g in GEO}
    rows = []
    for ds in DSS:
        R = json.load(open(os.path.join(OUT, ds, "results.json")))
        keys = sorted({k for v in R.values() for m in v.values() if isinstance(m, dict) for k in m if "|" in k})
        for key in keys:
            if key == "T3|seen":      # K-Ont's ancestor rows of training individuals are this set's answers
                continue
            k = rr(R, "kanc", key)
            if k is None:
                continue
            cover["kanc"] += 1
            row = {"ds": ds, "set": key, "n": len(k), "kanc": float(k.mean())}
            for a in allm:
                if rr(R, a, key) is not None:
                    cover[a] += 1
            for fam, arms in list(FAM.items()) + [("All baselines not trained on K-Ont's rows", indep), ("All baselines", allm)]:
                cand = [(a, rr(R, a, key)) for a in arms]
                cand = [(a, v) for a, v in cand if v is not None]
                if not cand:
                    tally[fam]["n/a"] += 1
                    row[fam] = None
                    continue
                a, v = max(cand, key=lambda x: x[1].mean())
                m, lo, hi = boot(k - v)
                vd = verdict(lo, hi)
                tally[fam][vd] += 1
                row[fam] = {"best": a, "MRR": float(v.mean()), "diff": [m, lo, hi], "verdict": vd}
            for h, e, lab in GEO:
                a, b = rr(R, h, key), rr(R, e, key)
                if a is None or b is None:
                    continue
                m, lo, hi = boot(a - b)
                vd = verdict(lo, hi)
                gtally[lab][vd] += 1
                J["geometry"].append({"ds": ds, "set": key, "pair": lab, "hyp": float(a.mean()), "euc": float(b.mean()),
                                      "diff": [m, lo, hi], "verdict": vd})
            rows.append(row)
    J["sets"], J["tally"], J["coverage"], J["geo_tally"] = rows, tally, cover, gtally

    md += ["## K-Ont (final recipe) vs the best model of each family, per test set", "",
           "| Dataset | Set | n | K-Ont | " + " | ".join(FAM) + " |", "|---|---|---|---|" + "---|" * len(FAM)]
    for r in rows:
        cells = []
        for fam in FAM:
            c = r[fam]
            cells.append("n/a" if c is None else f"{c['best']} {c['MRR']:.3f} ({c['diff'][0]:+.3f} [{c['diff'][1]:+.3f}, {c['diff'][2]:+.3f}] {c['verdict']})")
        md.append(f"| {r['ds']} | {r['set']} | {r['n']} | {r['kanc']:.3f} | " + " | ".join(cells) + " |")
    md += ["", "## Tally (K-Ont vs best of family; n/a = no model of that family can answer the set)", "",
           "| Family | win | tie | loss | n/a |", "|---|---|---|---|---|"]
    for f, t in tally.items():
        md.append(f"| {f} | {t['win']} | {t['tie']} | {t['loss']} | {t['n/a']} |")
    md += ["", "## Coverage: test sets each method can answer (of %d)" % cover["kanc"], "",
           "| Method | sets |", "|---|---|"] + [f"| {a} | {c} |" for a, c in cover.items()]
    md += ["", "## Geometry decision test: hyperbolic minus Euclidean (same rows, loss, steps, start, dim)", "",
           "| Dataset | Set | Pair | Hyperbolic | Euclidean | diff [95%] | verdict |", "|---|---|---|---|---|---|---|"]
    for g in J["geometry"]:
        md.append(f"| {g['ds']} | {g['set']} | {g['pair']} | {g['hyp']:.3f} | {g['euc']:.3f} | "
                  f"{g['diff'][0]:+.3f} [{g['diff'][1]:+.3f}, {g['diff'][2]:+.3f}] | {g['verdict']} |")
    md += ["", "| Pair | win | tie | loss |", "|---|---|---|---|"] + \
          [f"| {p} | {t['win']} | {t['tie']} | {t['loss']} |" for p, t in gtally.items()]
    open(os.path.join(OUT, "paper_tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(os.path.join(OUT, "paper_tables.json"), "w"), indent=1)
    print("\n".join(md))




LAB = {"ont0": "OnT", "ont": "OnT-T", "bx": "Box2EL-rw", "transe": "TransE", "rotate": "RotatE", "complex": "ComplEx",
       "rgcn": "R-GCN", "compgcn": "CompGCN", "joie": "JOIE", "sage": "SAGE", "gat": "GAT", "sbert": "SBERT",
       "hit": "HiT", "bienc": "Bi-enc."}
DSN = {"dbpedia": "DBpedia", "wordnet": "WordNet", "aifb": "AIFB", "mutag": "MUTAG", "battery": "Battery"}
SETN = {"T1|seen": "type, seen", "T1|unseen": "type, unseen", "T1|unseen_class": "type, unseen class",
        "T2|seen": "relation, seen", "T2|unseen": "relation, unseen", "T3|unseen": "inference, unseen"}


def latex():
    J = json.load(open(os.path.join(OUT, "paper_tables.json")))
    fams = list(FAM)
    L = [r"\begin{tabular}{llr" + "c" * (1 + len(fams)) + "}", r"\toprule",
         r"Data & Test set & $n$ & \textbf{K-Ont} & OnT family & KG emb. & GNN & SBERT & K-Ont rows$^\ast$ \\",
         r"\midrule"]
    prev = None
    for r in J["sets"]:
        vals = [r["kanc"]] + [r[f]["MRR"] for f in fams if r[f]]
        best = max(vals)
        def fmt(v, extra=""):
            s = f"{v:.2f}"
            return (r"\textbf{" + s + "}" if abs(v - best) < 5e-3 else s) + extra
        cells = [fmt(r["kanc"])]
        for f in fams:
            c = r[f]
            if c is None:
                cells.append("n/a")
                continue
            mark = {"win": r"$^{-}$", "loss": r"$^{+}$", "tie": ""}[c["verdict"]]
            lab = "" if f == "SBERT zero-shot" else r" {\tiny " + LAB[c["best"]] + "}"
            cells.append(fmt(c["MRR"], mark) + lab)
        ds = DSN[r["ds"]] if r["ds"] != prev else ""
        if prev and r["ds"] != prev:
            L.append(r"\addlinespace[1pt]")
        prev = r["ds"]
        L.append(f"{ds} & {SETN[r['set']]} & {r['n']:,} & " + " & ".join(cells) + r" \\")
    t = J["tally"]
    L += [r"\midrule", r"\multicolumn{4}{l}{K-Ont wins / ties / losses} & " +
          " & ".join(f"{t[f]['win']} / {t[f]['tie']} / {t[f]['loss']}" + (f" ({t[f]['n/a']} n/a)" if t[f]["n/a"] else "")
                     for f in fams) + r" \\", r"\bottomrule", r"\end{tabular}"]
    G = J["geo_tally"]
    L2 = [r"\begin{tabular}{lccc}", r"\toprule", r"Pair (same rows, loss, steps) & Hyp. better & Tie & Euc. better \\",
          r"\midrule"] + [f"{p} & {v['win']} & {v['tie']} & {v['loss']} \\\\" for p, v in G.items()] + \
         [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "paper_table_main.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    open(os.path.join(OUT, "paper_table_geo.tex"), "w", encoding="utf-8").write("\n".join(L2) + "\n")
    print("\n".join(L + [""] + L2))


if __name__ == "__main__":
    main()
    latex()
