"""What K-Ont returns for one held-out material, next to OnT (the starting model): the ranked outputs shown in the
technical deck. Nothing is trained here.

  1 typing      classes ranked by OnT's subsumption score  s(x, C) = -(d(x, C) + lambda * (|C| - |x|))
  2 family      the 9 structure families ranked for the material's crystal through the learned rotation of
                "has structure family" (OnT has no such relation for this graph: plain distance to the class)
  3 role        positive / negative electrode through "belongs to electrode"
  4 framework   K-Ont retriever (P2 model): known materials ranked for a composition-only query, cosine

    .venv/Scripts/python.exe abox/kont_output_example.py [--material material/mp-...]
Output: data/hyperbolic_proof/output_example.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "OnT"))
sys.path.insert(0, os.path.join(HERE, "abox"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from ont.hit import HierarchyTransformer  # noqa: E402
from ont.model import OntologyTransformer  # noqa: E402
from phase5_checks import FAMILY_READABLE, ROLE_SENT  # noqa: E402

RUN = os.path.join(HERE, "data", "runs", "full_grow5000_v2")
ABOX = os.path.join(HERE, "data", "battgpt_abox_grow_5000_v2")
LABEL = ("Structure family:", "Battery role:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", default=None)
    a = ap.parse_args()
    ld = lambda f: json.load(open(os.path.join(ABOX, f), encoding="utf-8"))
    ents, vm, vc = ld("entities.json"), ld("verbalizations_materials_full.json"), ld("verbalizations_crystals_full.json")
    split = json.load(open(os.path.join(HERE, "data", "split_grow_5000.json")))
    classes = [v for _, v in sorted(json.load(open(os.path.join(RUN, "data", "concept_names.json"))).items(), key=lambda kv: int(kv[0]))]
    test = set(split["test_materials"])
    mat = a.material
    if mat is None:  # a held-out cathode with a structure family
        for m in sorted(test):
            e = ents["materials"][m]
            c = e.get("crystal") or e.get("structure")
            if e.get("battery_role") == "PositiveElectrode" and c and ents["crystals"].get(c, {}).get("structure_family") == "OlivineStructure":
                mat = m
                break
    e = ents["materials"][mat]
    cry = e.get("crystal") or e.get("structure")
    after = OntologyTransformer.from_pretrained(os.path.join(RUN, "final"))
    after.hit_model.eval()
    dev = next(after.hit_model.parameters()).device
    before = HierarchyTransformer.from_pretrained("Hui97/OnT-MiniLM-L12-galen", device=dev).eval()
    man, lam = after.manifold, after.best_lambda or 0.0

    def enc(m, s):
        with torch.no_grad():
            return m.encode(s, batch_size=64, convert_to_tensor=True, show_progress_bar=False).float()

    def score(x, P):
        return -(man.dist(x.unsqueeze(0), P) + lam * (man.dist0(P) - man.dist0(x)))

    out = {"material": mat, "crystal": cry, "held_out": mat in test, "formula": e.get("formula"),
           "true": {"role": e.get("battery_role"), "family": ents["crystals"][cry].get("structure_family")},
           "sentence": vm[mat], "crystal_sentence": vc[cry], "lambda": lam, "curvature": float(man.c)}
    strip = lambda s: "\n".join(l for l in s.split("\n") if not l.startswith(LABEL))
    fam_keys = sorted(FAMILY_READABLE)
    fam_sent = [f"Structure family: {FAMILY_READABLE[k]}" for k in fam_keys]
    role_keys = sorted(ROLE_SENT)
    for tag, model in (("OnT", before), ("K-Ont", after.hit_model)):
        x, xc, C = enc(model, [strip(vm[mat])])[0], enc(model, [strip(vc[cry])])[0], enc(model, classes)
        s = score(x, C)
        top = s.argsort(descending=True)[:5].tolist()
        r = {"embedding_dim": int(x.numel()), "dist_from_origin": round(float(man.dist0(x)), 2),
             "typing_top5": [[classes[i], round(float(s[i]), 2)] for i in top],
             "rank_of_substance": int((s > s[classes.index("substance")]).sum()) + 1}
        if tag == "K-Ont":
            Tf = torch.tensor(after.encode_existence(["has structure family"] * len(fam_sent), fam_sent), device=dev)
            Tr = torch.tensor(after.encode_existence(["belongs to electrode"] * len(role_keys), [ROLE_SENT[k] for k in role_keys]), device=dev)
        else:
            Tf, Tr = enc(model, fam_sent), enc(model, [ROLE_SENT[k] for k in role_keys])
        sf, sr = score(xc, Tf), score(x, Tr)
        r["family_ranking"] = [[FAMILY_READABLE[fam_keys[i]], round(float(sf[i]), 2)] for i in sf.argsort(descending=True)[:4].tolist()]
        r["role_ranking"] = [[role_keys[i], round(float(sr[i]), 2)] for i in sr.argsort(descending=True).tolist()]
        out[tag] = r
    # framework retrieval for a new composition (the P2 retriever, cosine)
    ret = HierarchyTransformer.from_pretrained(os.path.join(HERE, "data", "runs", "kont_fw_minimal_plain", "final"), device=dev).eval()
    cands = json.load(open(os.path.join(HERE, "data", "gen30k", "template_candidates.json")))["formulas"]["Li-Al-V-O|Li3Al3V2O10"]
    import gzip
    full = {k.split("/")[-1]: v for k, v in vm.items()}
    rows = {}
    for r_ in json.load(gzip.open(os.path.join(HERE, "data", "crystallm", "kg_ext_pool.json.gz"), "rt", encoding="utf-8")):
        full.setdefault(r_["id"], r_["sentence"])
        rows[r_["id"]] = r_["formula"]
    ids = [c for c in cands["candidates"] if c in full]
    q = F.normalize(enc(ret, [cands["text"]]), dim=-1)[0]
    qb = F.normalize(enc(before, [cands["text"]]), dim=-1)[0]
    ce, cb = F.normalize(enc(ret, [full[c] for c in ids]), dim=-1), F.normalize(enc(before, [full[c] for c in ids]), dim=-1)
    name = lambda c: next((l.split(": ", 1)[1] for l in full[c].split("\n") if l.startswith("Formula:")), c)
    sg = lambda c: next((l.split(": ", 1)[1] for l in full[c].split("\n") if l.startswith("Space group:")), "")
    for tag, sc in (("K-Ont retriever", ce @ q), ("OnT (untrained for this)", cb @ qb)):
        out.setdefault("framework_query", cands["text"])
        out.setdefault("framework_ranking", {})[tag] = [[c, name(c), sg(c), round(float(sc[i]), 3)] for i, c in
                                                         ((i, ids[i]) for i in sc.argsort(descending=True)[:5].tolist())]
    out["framework_candidates"] = len(ids)
    json.dump(out, open(os.path.join(HERE, "data", "hyperbolic_proof", "output_example.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ("sentence", "crystal_sentence")}, indent=1, ensure_ascii=True))


if __name__ == "__main__":
    main()
