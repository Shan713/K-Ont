"""Experiment A, task 4: does each arm still do OnT's own job? OnT's GALEN prediction and inference benchmarks
(OnT authors' data, OnT's own evaluator, lambda on val.json), for the released OnT and every arm's seed-0 model.
Reuses abox/ont_galen_eval.py's loader.

    .venv/Scripts/python.exe expA/galen.py
"""
import json
import logging
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "abox"))
import ont_galen_eval as G  # noqa: E402  (sets up OnT imports and the evaluator patch)
import torch  # noqa: E402

OUT = os.path.join(HERE, "data", "expA", "galen.json")


def main():
    logging.basicConfig(level=logging.WARNING)
    models = {"ont0": G.MODELS["OnT-galen (published)"]}
    for ds in ("dbpedia", "wordnet", "aifb", "mutag", "battery"):
        for arm in ("ont", "bx", "kont", "kanc", "hit"):
            p = os.path.join(HERE, "data", "expA", ds, "runs", f"{arm}_s0", "final")
            if os.path.exists(p):
                models[f"{ds}/{arm}_s0"] = p
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for task in G.TASKS:
        names, val, test = G.load(task)
        for mname, path in models.items():
            key = f"{task} | {mname}"
            if key in res:
                continue
            m = G.OntologyTransformer.from_pretrained(path)
            m.hit_model.eval()
            ve = G.OnTEvaluator(m, G.fill(val["query_sentences"]), val["answer_ids"], names, batch_size=64)
            with torch.no_grad():
                ve(model=m.hit_model, epoch="validation")
                lam = float(ve.best_centri_weight)
                te = G.OnTEvaluator(m, G.fill(test["query_sentences"]), test["answer_ids"], names, batch_size=64)
                te(model=m.hit_model, best_centri_weight=lam, inference_mode="sentence")
            rows = {k: {c: (float(v) if not isinstance(v, str) else v) for c, v in r.items()} for k, r in te.results.iterrows()}
            res[key] = {"lambda": lam, "results": rows}
            json.dump(res, open(OUT, "w"), indent=1)
            print(key, "lambda", lam, {k: {c: round(r[c], 4) for c in ("H@1", "H@10", "MRR")} for k, r in rows.items()}, flush=True)
            del m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
