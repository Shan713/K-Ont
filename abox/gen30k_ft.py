"""Step 72: teach the K-Ont retriever stability, from the relaxed energies of Step 69.

The retriever of P2/P3 (kont_fw_minimal_plain) was trained to give a composition the framework a similar known
compound has. Here it is fine-tuned on what Step 69 measured: for each formula, the candidates' CHGNet energies after
relaxation. Loss: listwise, the model's softmax over a formula's candidates against softmax(-gap / tau), gap = relaxed
energy above the formula's best candidate. 5-fold cross-validation with folds split by formula; every score used in
the report comes from a model that never saw that formula. Templates and mixed-site formulas are trained together.

  train   (.venv, GPU)            -> data/gen30k/audit/ft_scores_<init>.json  {key: {candidate: score}}
  report  (.venv-crystallm, CPU)  -> data/gen30k/audit/ft_report.json

Fixed before the run: the fine-tuned ranker replaces K-Ont's as-built ranking if its first pick has a higher stable
share (relaxed E_hull <= 0.1 eV/atom) than the as-built first pick, 95% interval of the difference clear of zero, on
templates. `--init base` runs the same fine-tune from the plain OnT encoder (what K-Ont's training adds).

    .venv/Scripts/python.exe -u abox/gen30k_ft.py --stage train --init kont
    .venv/Scripts/python.exe -u abox/gen30k_ft.py --stage train --init base
    .venv-crystallm/Scripts/python.exe abox/gen30k_ft.py --stage report
"""
import argparse
import gzip
import json
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "abox"))
OUT = os.path.join(HERE, "data", "gen30k")
AUD = os.path.join(OUT, "audit")
TABLE = os.path.join(AUD, "energy_table.json")
INITS = {"kont": os.path.join(HERE, "data", "runs", "kont_fw_minimal_plain", "final"), "base": "Hui97/OnT-MiniLM-L12-galen"}
TIE = 0.005


def load_groups():
    """[(key, query text, [(candidate id, sentence, gap eV/atom)])]"""
    res = json.load(open(TABLE))
    cands = json.load(open(os.path.join(OUT, "template_candidates.json")))["formulas"]
    plan = json.load(open(os.path.join(OUT, "mixed_plan.json")))
    vm = json.load(open(os.path.join(HERE, "data", "battgpt_abox_grow_5000_v2", "verbalizations_materials_full.json"), encoding="utf-8"))
    full = {k.split("/")[-1]: v for k, v in vm.items()}
    for r in json.load(gzip.open(os.path.join(HERE, "data", "crystallm", "kg_ext_pool.json.gz"), "rt", encoding="utf-8")):
        full.setdefault(r["id"], r["sentence"])
    G = []
    for k, rows in res.items():
        if not rows:
            continue
        rows = [r for r in rows if "e1" in r and r.get("order") != "random" and r["id"] in full]
        if len(rows) < 3:
            continue
        kind, sysname, f = k.split("|")
        if kind == "T":
            text = cands[f"{sysname}|{f}"]["text"]
        else:
            o = min(plan[sysname][f], key=lambda o: (o["evenness"], o["n_atoms"]))
            text = "\n".join([f"Material: {f} (gen30k)", "Type: substance", f"Formula: {f}",
                              "Chemical system: " + "-".join(sorted(sysname.split("-"))), f"Sites: {o['n_atoms']}"])
        b = min(r["e1"] for r in rows)
        G.append((k, text, [(r["id"], full[r["id"]], r["e1"] - b) for r in rows]))
    return G


def stage_train(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(HERE, "OnT"))
    from ont.hit import HierarchyTransformer
    G = load_groups()
    random.Random(0).shuffle(G)
    dev, scores, t0 = "cuda", {}, time.time()
    print(f"{a.init}: {len(G)} formulas, {sum(len(g[2]) for g in G)} candidates", flush=True)
    for fold in range(a.folds):
        te = [g for i, g in enumerate(G) if i % a.folds == fold]
        tr = [g for i, g in enumerate(G) if i % a.folds != fold]
        random.seed(a.seed + fold)
        torch.manual_seed(a.seed + fold)
        model = HierarchyTransformer.from_pretrained(INITS[a.init]).to(dev)
        model.max_seq_length = 256
        logit_scale = torch.nn.Parameter(torch.tensor(3.0, device=dev))
        opt = torch.optim.AdamW([{"params": model.parameters(), "lr": a.lr}, {"params": [logit_scale], "lr": 1e-2}], weight_decay=0.01)
        steps = a.epochs * ((len(tr) + a.per_step - 1) // a.per_step)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.0, 1 - s / max(steps, 1)))

        def emb(texts):
            f = model.tokenize(texts)
            f = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in f.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return F.normalize(model(f)["sentence_embedding"].float(), dim=-1)
        if a.epochs:
            model.train()
        for ep in range(a.epochs):
            random.shuffle(tr)
            tot = 0.0
            for i in range(0, len(tr), a.per_step):
                batch = tr[i:i + a.per_step]
                et = emb([g[1] for g in batch])
                ec = emb([c[1] for g in batch for c in g[2]])
                loss, off = 0, 0
                for j, g in enumerate(batch):
                    n = len(g[2])
                    s = logit_scale.exp() * (ec[off:off + n] @ et[j])
                    tgt = torch.softmax(-torch.tensor([c[2] for c in g[2]], device=dev) / a.tau, 0)
                    loss = loss - (tgt * torch.log_softmax(s, 0)).sum()
                    off += n
                loss = loss / len(batch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item()
            print(f"  fold {fold} epoch {ep + 1}: loss {tot / ((len(tr) + a.per_step - 1) // a.per_step):.3f} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        model.eval()
        with torch.no_grad():
            for i in range(0, len(te), 16):
                batch = te[i:i + 16]
                et = emb([g[1] for g in batch])
                for j, g in enumerate(batch):
                    ec = torch.cat([emb([c[1] for c in g[2]][q:q + 32]) for q in range(0, len(g[2]), 32)])
                    scores[g[0]] = {c[0]: float(v) for c, v in zip(g[2], ec @ et[j])}
        del model, opt
        torch.cuda.empty_cache()
    tag = a.init + ("_noft" if a.epochs == 0 else "")
    json.dump(scores, open(os.path.join(AUD, f"ft_scores_{tag}.json"), "w"))
    print("done", len(scores))


def stage_report(a):
    from gen30k_audit import boot, hull_fn
    res, eh, rep = json.load(open(TABLE)), hull_fn(), {}
    runs = {t: json.load(open(os.path.join(AUD, f"ft_scores_{t}.json"))) for t in ("kont", "base", "kont_noft")
            if os.path.exists(os.path.join(AUD, f"ft_scores_{t}.json"))}

    def pct(v):
        return round(100 * statistics.mean(v), 1)
    for kind, name in (("T|", "templates"), ("M|", "mixed")):
        keys = [k for k in next(iter(runs.values())) if k.startswith(kind)]
        R = {"formulas": len(keys)}
        picks = {}
        for tag in ["as_built"] + list(runs):
            order = []
            for k in keys:
                rows = {r["id"]: r for r in res[k] if "e1" in r and r.get("order") != "random"}
                ids = [i for i in runs[next(iter(runs))][k] if i in rows]
                b = min(rows[i]["e1"] for i in ids)
                if tag == "as_built":
                    o = sorted(ids, key=lambda i: rows[i]["kont_rank"] if rows[i]["kont_rank"] else 999)
                else:
                    o = sorted(ids, key=lambda i: -runs[tag][k][i])
                order.append([(rows[i]["e1"], rows[i]["e1"] - b, eh(k.split("|")[-1], rows[i]["e1"]) <= 0.1, i) for i in o])
            picks[tag] = order
            R[tag] = {"is_best_pct": pct([o[0][1] <= TIE for o in order]),
                      "mean_gap_meV": round(1000 * statistics.mean(o[0][1] for o in order), 1),
                      "stable_pct": pct([o[0][2] for o in order]),
                      "top3_stable_pct": pct([min(o[:3])[2] for o in order])}
        for tag in runs:
            for ref in ("as_built", "base") if tag == "kont" else ("as_built",):
                if ref not in picks or ref == tag:
                    continue
                d = [p[0][0] - q[0][0] for p, q in zip(picks[tag], picks[ref])]
                s = [p[0][2] - q[0][2] for p, q in zip(picks[tag], picks[ref])]
                w, l = sum(v < -TIE for v in d), sum(v > TIE for v in d)
                R[tag][f"vs_{ref}"] = {"lower": w, "higher": l, "win_minus_loss_pts": round(100 * (w - l) / len(d), 1),
                                       "ci95": boot([100 * ((v < -TIE) - (v > TIE)) for v in d]),
                                       "stable_diff_pts": [round(100 * statistics.mean(s), 1), boot([100 * v for v in s])]}
        rep[name] = R
    json.dump(rep, open(os.path.join(AUD, "ft_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "report"])
    ap.add_argument("--init", default="kont", choices=list(INITS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.02, help="eV/atom: softness of the energy target")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"train": stage_train, "report": stage_report}[a.stage](a)
