"""Step 70: which ranker should pick the framework, and how much does relaxing the top k buy?

Uses the candidate energy table from gen30k_audit.py (--stage table): for each formula, several candidate
frameworks with CHGNet energy before (e0) and after (e1) relaxation.

Rankers compared on the same candidates (pick = the candidate each ranker puts first):
  kont      K-Ont score (as built)
  hull      lowest template / host E_hull
  random    mean over the randomly drawn candidates
  stretch   least cell stretch needed to pass the bond floors
  e0        lowest CHGNet energy before relaxation (one single-point, no relaxation)
  gbm       gradient boosting on K-Ont score, template E_hull, stretch, size     (5-fold, split by formula)
  gbm+e0    the same plus e0                                                      (5-fold, split by formula)
Also: best of each ranker's top k after relaxation (k = 1..4), which is "ranker proposes, CHGNet picks".

  .venv-crystallm/Scripts/python.exe abox/gen30k_rerank.py
"""
import json, os, statistics, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from gen30k_audit import TABLE, AUD, TIE, boot, hull_fn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

F0 = ["kont_score", "kont_c", "kont_rank", "e_hull_template", "ehull_c", "stretch", "n", "n_cands", "same_n"]


def load(kind):
    res, S = json.load(open(TABLE)), []
    for k, rows in res.items():
        if not k.startswith(kind) or not rows:
            continue
        rows = [dict(r, formula=k.split("|")[-1]) for r in rows if "e1" in r and r.get("order") != "random"]
        if len(rows) < 3:
            continue
        for r in rows:
            if r["kont_score"] is None:
                r["kont_score"], r["kont_rank"], r["unranked"] = float("nan"), 999, 1
        b, b0 = min(r["e1"] for r in rows), min(r["e0"] for r in rows)
        ks, hs = float(np.nanmean([r["kont_score"] for r in rows])), statistics.mean(r["e_hull_template"] for r in rows)
        nmin = min(r["n"] for r in rows)
        for r in rows:
            r.update(gap=r["e1"] - b, e0_c=r["e0"] - b0, kont_c=r["kont_score"] - ks, ehull_c=r["e_hull_template"] - hs,
                     same_n=float(r["n"] == nmin))
        S.append(rows)
    return S


def cv_scores(S, feats, seed=0):
    X = np.array([[r[f] for f in feats] for rows in S for r in rows], float)
    y = np.array([1000 * r["gap"] for rows in S for r in rows])
    g = np.array([i for i, rows in enumerate(S) for _ in rows])
    out = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4, random_state=seed)
        m.fit(X[tr], np.log1p(y[tr]))
        out[te] = m.predict(X[te])
    it = iter(out)
    return [[next(it) for _ in rows] for rows in S]


def main():
    eh, rep = hull_fn(), {}
    for kind, name in (("T|", "templates"), ("M|", "mixed")):
        S = load(kind)
        score = {
            "kont": [[r["kont_rank"] for r in rows] for rows in S],
            "hull": [[r["e_hull_template"] for r in rows] for rows in S],
            "stretch": [[r["stretch"] for r in rows] for rows in S],
            "e0": [[r["e0"] for r in rows] for rows in S],
            "gbm": cv_scores(S, F0),
            "gbm+e0": cv_scores(S, F0 + ["e0_c"]),
        }
        stable = lambda r: eh(r["formula"], r["e1"]) <= 0.1
        R = {"formulas": len(S), "candidates": sum(len(x) for x in S)}
        rnd = [[r for r in rows if "random" in r["tags"]] for rows in S]
        rnd = [x for x in rnd if x]
        R["random"] = {"is_best_pct": round(100 * statistics.mean(statistics.mean(r["gap"] <= TIE for r in x) for x in rnd), 1),
                       "mean_gap_meV": round(1000 * statistics.mean(statistics.mean(r["gap"] for r in x) for x in rnd), 1),
                       "stable_pct": round(100 * statistics.mean(statistics.mean(stable(r) for r in x) for x in rnd), 1)}
        R["oracle"] = {"stable_pct": round(100 * statistics.mean(stable(min(rows, key=lambda r: r["e1"])) for rows in S), 1)}
        picks = {}
        for nm, sc in score.items():
            order = [[rows[i] for i in np.argsort(s, kind="stable")] for rows, s in zip(S, sc)]
            picks[nm] = [o[0] for o in order]
            R[nm] = {"is_best_pct": round(100 * statistics.mean(o[0]["gap"] <= TIE for o in order), 1),
                     "mean_gap_meV": round(1000 * statistics.mean(o[0]["gap"] for o in order), 1),
                     "median_gap_meV": round(1000 * statistics.median(o[0]["gap"] for o in order), 1),
                     "stable_pct": round(100 * statistics.mean(stable(o[0]) for o in order), 1),
                     "top_k": {str(k): {"is_best_pct": round(100 * statistics.mean(min(r["gap"] for r in o[:k]) <= TIE for o in order), 1),
                                        "mean_gap_meV": round(1000 * statistics.mean(min(r["gap"] for r in o[:k]) for o in order), 1),
                                        "stable_pct": round(100 * statistics.mean(stable(min(o[:k], key=lambda r: r["e1"])) for o in order), 1)}
                               for k in (2, 3, 4)}}
        for nm in ("hull", "stretch", "e0", "gbm", "gbm+e0"):
            d = [p["e1"] - q["e1"] for p, q in zip(picks[nm], picks["kont"]) if p["id"] != q["id"]]
            w, l = sum(v < -TIE for v in d), sum(v > TIE for v in d)
            R[nm]["vs_kont"] = {"differ": len(d), "lower": w, "higher": l, "tie": len(d) - w - l,
                                "win_minus_loss_pts": round(100 * (w - l) / max(len(S), 1), 1),
                                "ci95": boot([100 * ((v < -TIE) - (v > TIE)) for v in d] + [0] * (len(S) - len(d)))}
            s = [stable(p) - stable(q) for p, q in zip(picks[nm], picks["kont"])]
            R[nm]["stable_minus_kont_pts"] = [round(100 * statistics.mean(s), 1), boot([100 * v for v in s])]
        rep[name] = R
    json.dump(rep, open(os.path.join(AUD, "rerank_report.json"), "w"), indent=1)
    for name, R in rep.items():
        print(f"\n{name}: {R['formulas']} formulas, {R['candidates']} candidates; oracle stable {R['oracle']['stable_pct']}")
        print(f"  {'random':8s} best {R['random']['is_best_pct']:5.1f}  gap {R['random']['mean_gap_meV']:6.1f}  stable {R['random']['stable_pct']:5.1f}")
        for nm in ("kont", "hull", "stretch", "e0", "gbm", "gbm+e0"):
            r = R[nm]
            print(f"  {nm:8s} best {r['is_best_pct']:5.1f}  gap {r['mean_gap_meV']:6.1f} (med {r['median_gap_meV']:5.1f})  stable {r['stable_pct']:5.1f}"
                  f"  | top2/3/4 stable {r['top_k']['2']['stable_pct']}/{r['top_k']['3']['stable_pct']}/{r['top_k']['4']['stable_pct']}"
                  f"  best {r['top_k']['2']['is_best_pct']}/{r['top_k']['3']['is_best_pct']}/{r['top_k']['4']['is_best_pct']}"
                  + (f"  | vs kont {r['vs_kont']['win_minus_loss_pts']:+.1f} {r['vs_kont']['ci95']}  stable {r['stable_minus_kont_pts']}" if nm != "kont" else ""))


if __name__ == "__main__":
    main()


def proposer():
    """Is K-Ont a better proposer? Best relaxed energy of K-Ont's top 3 against 3 random candidates, same formula."""
    eh, out = hull_fn(), {}
    for kind, name in (("T|", "templates"), ("M|", "mixed")):
        d, sk, sr = [], [], []
        for rows in load(kind):
            K = sorted((r for r in rows if "kont" in r["tags"]), key=lambda r: r["kont_rank"])[:3]
            Rn = [r for r in rows if "random" in r["tags"]][:3]
            if len(K) < 3 or len(Rn) < 3 or {r["id"] for r in K} == {r["id"] for r in Rn}:
                continue
            a, b = min(K, key=lambda r: r["e1"]), min(Rn, key=lambda r: r["e1"])
            d.append(a["e1"] - b["e1"]); sk.append(eh(a["formula"], a["e1"]) <= 0.1); sr.append(eh(b["formula"], b["e1"]) <= 0.1)
        w, l = sum(v < -TIE for v in d), sum(v > TIE for v in d)
        out[name] = {"formulas": len(d), "kont3_lower": w, "random3_lower": l, "tie": len(d) - w - l,
                     "win_minus_loss_pts": round(100 * (w - l) / len(d), 1), "ci95": boot([100 * ((v < -TIE) - (v > TIE)) for v in d]),
                     "kont3_stable_pct": round(100 * statistics.mean(sk), 1), "random3_stable_pct": round(100 * statistics.mean(sr), 1),
                     "stable_diff_ci95": boot([100 * (x - y) for x, y in zip(sk, sr)])}
    p = os.path.join(AUD, "rerank_report.json")
    rep = json.load(open(p)); rep["proposer_top3"] = out; json.dump(rep, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    proposer()
