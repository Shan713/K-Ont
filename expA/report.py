"""Experiment A, step 4: tables. Each model with its native input (ont0/ont: description, bx: name, kont: description);
MRR mean +- sd over seeds [Hits@10]; paired bootstrap of K-Ont minus each baseline on the per-query reciprocal
rank averaged over the seeds (95% interval). Writes data/expA/report.md and data/expA/summary.json.

    .venv/Scripts/python.exe expA/report.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "expA")
ARMS = [("ont0", "desc", "OnT released"), ("ont", "desc", "OnT (TBox-trained)"), ("bx", "name", "OnT + Box2EL rewrite"),
        ("kont", "desc", "K-Ont")]
EXTRA = [("bx", "desc", "OnT + rewrite, fed descriptions"), ("kont", "name", "K-Ont, fed names only"),
         ("kanc", "desc", "K-Ont + ancestor rows (follow-up)")]
BASE = [("hit", "desc", "HiT recipe"), ("bienc", "desc", "Euclidean bi-encoder"), ("sbert", "desc", "SBERT zero-shot"),
        ("rgcn", "name", "R-GCN"), ("sage", "desc", "GraphSAGE + text"), ("joie", "name", "JOIE"),
        ("transe", "name", "TransE"), ("rotate", "name", "RotatE"), ("complex", "name", "ComplEx"),
        ("compgcn", "name", "CompGCN"), ("gat", "desc", "GAT + text")]
GEOM = [("hyp_sb", "desc", "Hyperbolic contrastive (SBERT start)"), ("euc_ont", "desc", "Euclidean contrastive (OnT start)"),
        ("hyp_ont", "desc", "Hyperbolic contrastive (OnT start)"), ("hyp32", "desc", "Hyperbolic contrastive, 32-d"),
        ("euc32", "desc", "Euclidean contrastive, 32-d")]
TASK = {"T1": "Type prediction", "T2": "Relation prediction", "T3": "Type inference"}
SETTING = {"seen": "seen individuals", "unseen": "unseen individuals", "unseen_class": "unseen classes"}


def runs(R, arm):
    return [k for k in R if k == arm] if arm == "ont0" else sorted(k for k in R if k.startswith(arm + "_s"))


def rr(R, arm, mode, key):
    ks = [k for k in runs(R, arm) if key in R[k][mode]]
    return np.array([R[k][mode][key]["_rr"] for k in ks]) if ks else None


def boot(d, n=2000, seed=0):
    g = np.random.default_rng(seed)
    b = [d[g.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    md, S = ["# Experiment A: OnT's own benchmark extended to individuals", ""], {}
    for ds in ("dbpedia", "wordnet", "aifb", "mutag", "battery"):
        fn = os.path.join(OUT, ds, "results.json")
        if not os.path.exists(fn):
            continue
        R = json.load(open(fn))
        keys = sorted({k for v in R.values() for m in v.values() for k in m if "|" in k})
        S[ds] = {}
        md += [f"## {ds}", "", "| Task | Setting | n | " + " | ".join(a[2] for a in ARMS + EXTRA + BASE + GEOM) + " |",
               "|---|---|---|" + "---|" * len(ARMS + EXTRA + BASE + GEOM)]
        for key in keys:
            t, s = key.split("|")
            n = next(R[k][m][key]["n"] for k in R for m in R[k] if key in R[k][m])
            cells = []
            for arm, mode, _ in ARMS + EXTRA + BASE + GEOM:
                a = rr(R, arm, mode, key)
                if a is None:
                    cells.append("n/a")
                    continue
                mrr = a.mean(1)
                h10 = np.mean([R[k][mode][key]["H10"] for k in runs(R, arm)])
                cells.append(f"{mrr.mean():.3f}" + (f" ± {mrr.std():.3f}" if len(mrr) > 1 else "") + f" [{100 * h10:.0f}]")
                S[ds].setdefault(key, {})[f"{arm}/{mode}"] = {"MRR": round(float(mrr.mean()), 4), "sd": round(float(mrr.std()), 4),
                                                             "H10": round(float(h10), 4), "seeds": len(mrr)}
            md.append(f"| {TASK[t]} | {SETTING[s]} | {n} | " + " | ".join(cells) + " |")
        md += ["", "MRR mean ± sd over seeds [Hits@10 %]. Paired bootstrap, K-Ont minus baseline, MRR (per-query reciprocal "
               "rank averaged over seeds), 95% interval:", ""]
        k0 = None
        for key in keys:
            k = rr(R, "kont", "desc", key)
            if k is None:
                continue
            k0 = k.mean(0)
            parts = []
            for arm, mode, lab in ARMS[:3]:
                b = rr(R, arm, mode, key)
                if b is None:
                    continue
                m, lo, hi = boot(k0 - b.mean(0))
                parts.append(f"vs {lab} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                S[ds][key][f"kont-minus-{arm}"] = [round(m, 4), round(lo, 4), round(hi, 4)]
            a = rr(R, "kanc", "desc", key)
            o = rr(R, "ont", "desc", key)
            if a is not None and o is not None:
                m, lo, hi = boot(a.mean(0) - o.mean(0))
                parts.append(f"[follow-up] K-Ont + ancestor rows vs OnT (TBox-trained) {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                S[ds][key]["kanc-minus-ont"] = [round(m, 4), round(lo, 4), round(hi, 4)]
            for arm, mode, lab in BASE:
                b = rr(R, arm, mode, key)
                if a is not None and b is not None:
                    m, lo, hi = boot(a.mean(0) - b.mean(0))
                    parts.append(f"K-Ont + ancestor rows vs {lab} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                    S[ds][key][f"kanc-minus-{arm}"] = [round(m, 4), round(lo, 4), round(hi, 4)]
            md.append(f"- {TASK[key.split('|')[0]]}, {SETTING[key.split('|')[1]]}: " + "; ".join(parts))
        md.append("")
    gf = os.path.join(OUT, "galen.json")
    if os.path.exists(gf):
        Gj = json.load(open(gf))
        md += ["## Task 4: OnT's GALEN benchmark (does OnT's own job survive?)", "",
               "| Model | prediction MRR | prediction H@10 | inference MRR | inference H@10 |", "|---|---|---|---|---|"]
        names = sorted({k.split(" | ")[1] for k in Gj}, key=lambda x: (x != "ont0", x))
        for nm in names:
            c = []
            for task in ("prediction", "inference"):
                r = Gj.get(f"{task} | {nm}", {}).get("results", {})
                row = r.get("sentence_combined") or (list(r.values())[-1] if r else None)
                c += [f"{row['MRR']:.3f}", f"{row['H@10']:.3f}"] if row else ["", ""]
            md.append(f"| {nm} | " + " | ".join(c) + " |")
        S["galen"] = Gj
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
