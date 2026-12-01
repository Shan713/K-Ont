"""Real numbers from the release K-Ont checkpoint for the explainer PDF (CPU only)."""
import json, sys
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from geoopt.manifolds import PoincareBall

ROOT = sys.argv[1]
OUT = sys.argv[2]
torch.set_num_threads(2)
m = SentenceTransformer(ROOT + "/data/runs/full_grow5000_v2/final", device="cpu")
ball = PoincareBall(c=1 / 384)
V = json.load(open(ROOT + "/data/battgpt_abox_grow_5000_v2/verbalizations_materials_full.json", encoding="utf-8"))
C = json.load(open(ROOT + "/data/battgpt_abox_grow_5000_v2/verbalizations_crystals_full.json", encoding="utf-8"))
E = json.load(open(ROOT + "/data/battgpt_abox_grow_5000_v2/entities.json", encoding="utf-8"))["materials"]

lfp = V["material/mp-19017"]
tok = m.tokenizer
ids = tok(lfp)["input_ids"]
toks = tok.convert_ids_to_tokens(ids)

def enc(xs):
    return torch.tensor(m.encode(xs, batch_size=16, convert_to_numpy=True))

def d(a, b):
    return float(ball.dist(a, b))

def d0(a):
    return float(ball.dist0(a))

classes = ["substance", "crystal structure", "chemical element", "battery role", "space group", "crystal system"]
cx = enc(classes)
x = enc([lfp])[0]
res = {"tokens_n": len(ids), "tokens_first": toks[:40], "tokens_last": toks[-12:],
       "sentence": lfp, "x_first8": [round(float(v), 3) for v in x[:8]],
       "x_euclid_norm": round(float(x.norm()), 3), "x_d0": round(d0(x), 3), "ball_radius": round(384 ** 0.5, 2),
       "classes": {c: {"dist_to_LFP": round(d(x, cx[i]), 3), "d0": round(d0(cx[i]), 3)} for i, c in enumerate(classes)}}
lam = 0.0
res["score_lambda"] = lam
res["scores"] = {c: round(-(d(x, cx[i]) + lam * (d0(cx[i]) - d0(x))), 3) for i, c in enumerate(classes)}

# own crystal vs same-chemsys crystals, via the is-a text "has structure some <crystal>"
fam = ["mp-19017", "mp-19294", "mp-19430", "mp-26181", "mp-540433", "mp-776769", "mp-1101593", "mp-766373"]
parents = ["has structure some " + C["crystal/" + k] for k in fam]
px = enc(parents)
res["hasStructure"] = [{"crystal_of": k, "formula": E["material/" + k]["formula"],
                        "sg": C["crystal/" + k].split("\n")[1],
                        "score": round(-(d(x, px[i]) + lam * (d0(px[i]) - d0(x))), 3)} for i, k in enumerate(fam)]

# unseen-style: a material never in the KG, written in the same template
new = lfp.replace("LiFePO4 (mp-19017)", "LiMnPO4 (new)").replace("Formula: LiFePO4", "Formula: LiMnPO4") \
         .replace("Fe-Li-O-P", "Li-Mn-O-P").replace("Fe:4", "Mn:4").replace("of LiFePO4", "of LiMnPO4")
nx = enc([new])[0]
res["new_LiMnPO4"] = {"d_to_LFP": round(d(nx, x), 3), "d0": round(d0(nx), 3),
                      "dist_to_classes": {c: round(d(nx, cx[i]), 3) for i, c in enumerate(classes)}}

# nearest neighbours of LFP among 600 materials
keys = list(V)[:600]
if "material/mp-19017" not in keys:
    keys.append("material/mp-19017")
allx = enc([V[k] for k in keys])
dd = torch.stack([ball.dist(x, allx[i]) for i in range(len(keys))])
order = torch.argsort(dd)[:6]
res["nn"] = [{"id": keys[i].split("/")[1], "formula": E[keys[i]]["formula"], "d": round(float(dd[i]), 3)} for i in order]

# identical text -> identical point
a, b = enc([lfp, lfp])
res["identical_text_distance"] = float(ball.dist(a, b))

# 2-D picture: classes + 40 materials + 40 crystals via logmap0 + PCA, rescaled into unit disk by d0
mk = keys[:40]
ck = ["crystal/" + k.split("/")[1] for k in mk if "crystal/" + k.split("/")[1] in C][:40]
pts = torch.cat([cx, enc([V[k] for k in mk]), enc([C[k] for k in ck]), x[None], nx[None]])
tan = ball.logmap0(pts).numpy()
tan = tan - tan.mean(0)
u, s, vt = np.linalg.svd(tan, full_matrices=False)
xy = tan @ vt[:2].T
r = np.array([d0(p) for p in pts])
xy = xy / np.linalg.norm(xy, axis=1, keepdims=True) * (np.tanh(r / 2 * (1 / 384) ** 0.5 * 4))[:, None]
res["pca2d"] = {"xy": xy.round(4).tolist(), "d0": r.round(3).tolist(), "n_cls": len(classes), "n_mat": len(mk),
                "n_cry": len(ck), "labels": classes}
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k not in ("pca2d", "tokens_first", "sentence")}, indent=1, ensure_ascii=False))
print(res["tokens_first"])
