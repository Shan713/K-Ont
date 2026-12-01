"""Simple draw.io-style block diagrams for the panel-review deck (each also saved as .drawio and .svg).

    .venv-crystallm/Scripts/python.exe docs/diagrams/make_panel_diagrams.py
Writes docs/diagrams/panel/P1_OnT ... P6_Hautier_vs_KOnt .{drawio,svg,png}
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagram_lib import Diagram  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "panel")
os.makedirs(OUT, exist_ok=True)
W, H = 210, 70
X = [30 + i * 255 for i in range(5)]
ONT, KO, DATA, GREEN, SAND, OPT = "b_teal", "b_navy", "b_grey", "b_green", "b_sand", "b_slate"


def B(D, x, y, title, sub, kind=DATA, w=W, h=H, dashed=False):
    return D.box(x, y, w, h, title, ["^" + sub] if sub else [], kind, tsize=15, bsize=12.5, align="center", valign="middle", r=1,
                 lw=2.6 if kind in (KO,) else 1.3, dashed=dashed)


def chain(D, boxes):
    for a, b in zip(boxes, boxes[1:]):
        D.edge([D.P(a, "r"), D.P(b, "l")])


def ont():
    D = Diagram(1320, 410, "", "")
    P = D.P
    D.lane(10, 10, 1300, 120, "INPUT", style="dashed")
    a = [B(D, X[0], 45, "Ontology (TBox)", "classes and axioms (OWL)"), B(D, X[1], 45, "Verbaliser", "axiom → English sentence", ONT),
         B(D, X[2], 45, "Training triples", "child · parent · wrong parent", ONT)]
    chain(D, a)
    D.lane(10, 145, 1300, 255, "MODEL", style="dashed")
    m = [B(D, X[0], 185, "Sentence encoder", "MiniLM-L12 · 384 dimensions", ONT), B(D, X[1], 185, "Mean pooling", "one vector per sentence", ONT),
         B(D, X[2], 185, "Poincaré ball", "the vector is a point", ONT), B(D, X[3], 185, "Hierarchy losses", "same branch + depth", ONT),
         B(D, X[4], 185, "Subsumption score", "ranks the parents of a concept", ONT)]
    chain(D, m)
    r = [B(D, X[0], 300, "Relation name", "e.g. “has part”"), B(D, X[1], 300, "Relation layer", "name → rotation angles", ONT),
         B(D, X[2], 300, "Rotated target", "point for “has r some C”", ONT)]
    chain(D, r)
    D.edge([P(r[2], "r"), (X[3] + W / 2, 333), P(m[3], "b")])
    D.edge([P(a[2], "b"), (X[2] + W / 2, 137), (156, 137), P(m[0], "t", 0.6)])
    D.save(os.path.join(OUT, "P1_OnT"), "OnT")


def kont():
    D = Diagram(1320, 560, "", "")
    P = D.P
    D.lane(10, 10, 1300, 205, "INPUT", style="dashed")
    t = [B(D, X[0], 42, "Ontology (TBox)", "classes and axioms"), B(D, X[1], 42, "Verbaliser", "axiom → sentence", ONT), B(D, X[2], 42, "Class rows", "C ⊑ D,  C ⊑ ∃r.D", ONT)]
    chain(D, t)
    k = [B(D, X[0], 135, "Knowledge graph (ABox)", "5,000 materials and crystals"), B(D, X[1], 135, "Individual verbaliser", "“Label: value” sentence", KO),
         B(D, X[2], 135, "Held-out split", "20% of materials never seen", KO), B(D, X[3], 135, "Individual rows", "x ⊑ C,  x ⊑ ∃r.y", KO)]
    chain(D, k)
    mg = B(D, X[4], 88, "Merge", "ontology rows kept at 15%", KO)
    D.edge([P(t[2], "r"), (X[4] + W / 2, 75), P(mg, "t")])
    D.edge([P(k[3], "r"), (X[4] + W / 2, 168), P(mg, "b")])
    D.lane(10, 225, 1300, 120, "MODEL", style="dashed")
    m = [B(D, X[0], 262, "Sentence encoder", "same weights for all text", ONT), B(D, X[1], 262, "Poincaré ball", "classes and individuals together", ONT),
         B(D, X[2], 262, "Relation rotation", "has structure · family · role", ONT), B(D, X[3], 262, "OnT losses", "clustering · centripetal · existence", ONT),
         B(D, X[4], 262, "In-batch negatives", "another row's individual is the wrong answer", KO)]
    chain(D, m)
    D.edge([P(mg, "r"), (1292, 121), (1292, 219), (156, 219), P(m[0], "t", 0.6)])
    D.lane(10, 355, 1300, 195, "OUTPUT", style="dashed")
    o = [B(D, X[0], 395, "Typing", "class of an unseen material"), B(D, X[1], 395, "Structure family", "one of nine families"),
         B(D, X[2], 395, "Battery role", "cathode or anode"), B(D, X[3], 395, "Own crystal", "which crystal belongs to it")]
    rf = B(D, X[4], 395, "Retrieval fine-tune", "“has the framework of” + retention", KO)
    kr = B(D, X[4], 478, "K-Ont retriever", "used for crystal generation", GREEN)
    D.edge([P(m[0], "b", 0.3), (X[0] + 0.3 * W, 350)], arrow=False)
    D.edge([(X[0] + 0.3 * W, 350), (X[4] + W / 2, 350)], arrow=False, label="trained encoder + subsumption score", label_at=(660, 350))
    for b in o + [rf]:
        D.edge([(P(b, "t")[0], 350), P(b, "t")])
    D.edge([P(rf, "b"), P(kr, "t")])
    D.save(os.path.join(OUT, "P2_KOnt"), "K-Ont")


def negatives():
    D = Diagram(1320, 300, "", "")
    for y, name, wrong, res, kind in ((10, "BEFORE  (OnT loss)", ("Wrong answer", "a class label, e.g. “space group”"), ("Link not learned", "own-crystal ranking near random"), ONT),
                                      (155, "AFTER  (K-Ont)", ("Wrong answer", "another material's crystal"), ("Link learned", "own crystal ranked first"), KO)):
        D.lane(10, y, 1300, 135, name, style="dashed")
        b = [B(D, X[0], y + 48, "Material", "its sentence"), B(D, X[1], y + 48, "Relation", "“has structure”", ONT), B(D, X[2], y + 48, "Right answer", "its own crystal"),
             B(D, X[3], y + 48, wrong[0], wrong[1], kind), B(D, X[4], y + 48, res[0], res[1], GREEN if kind == KO else SAND)]
        chain(D, b)
    D.save(os.path.join(OUT, "P3_Negatives"), "In-batch negatives")


def retrieval():
    D = Diagram(1320, 390, "", "")
    P = D.P
    D.lane(10, 10, 1300, 120, "INPUT", style="dashed")
    q = B(D, X[0], 45, "Query", "composition only: formula, elements, sites")
    c = B(D, X[2], 45, "Candidates", "known materials, same formula pattern")
    rs = B(D, X[4], 45, "Retention sets", "KG sentences · GALEN · relation phrases")
    D.lane(10, 145, 1300, 235, "TRAINING", style="dashed")
    e = B(D, X[1], 185, "K-Ont encoder", "shared by query and candidates", ONT)
    cs = B(D, X[2], 185, "Cosine similarity", "query against each candidate", KO)
    ll = B(D, X[3], 185, "Listwise loss", "same space group = right answer", KO)
    rl = B(D, X[4], 185, "Retention loss", "stay close to the earlier embeddings", KO)
    kr = B(D, X[3], 295, "K-Ont retriever (current model)", "retrieves frameworks and keeps typing, families, roles", GREEN, w=W + 255)
    chain(D, [e, cs, ll])
    D.edge([P(q, "b"), (X[0] + W / 2, 137), (X[1] + 0.3 * W, 137), P(e, "t", 0.3)])
    D.edge([P(c, "b"), (X[2] + W / 2, 137), (X[1] + 0.7 * W, 137), P(e, "t", 0.7)])
    D.edge([P(rs, "b"), P(rl, "t")], dashed=True)
    D.edge([P(ll, "b"), (X[3] + W / 2, 295)])
    D.edge([P(rl, "b"), (X[4] + W / 2, 295)])
    D.save(os.path.join(OUT, "P4_Retrieval"), "Retrieval fine-tune")


def crystal():
    D = Diagram(1320, 610, "", "")
    P = D.P
    w = 190
    C = [20 + i * 218 for i in range(6)]
    D.lane(10, 10, 1300, 120, "PREPARED ONCE", style="dashed")
    pool = B(D, C[1], 45, "Known-structure pool", "10,267 Materials Project structures", w=w)
    ret = B(D, C[2], 45, "K-Ont retriever", "“has the framework of”", KO, w=w)
    chg = B(D, C[5], 45, "CHGNet", "machine-learned force field", GREEN, w=w)
    D.lane(10, 145, 1300, 335, "PER CHEMICAL SYSTEM", style="dashed")
    yA, yM, yB = 205, 290, 385
    D.text(C[3], yA - 22, 400, "one-to-one template", 12, "bold", "#4B5563")
    D.text(C[3], yB + H + 6, 400, "host-based template (mixed-site)", 12, "bold", "#4B5563")
    f = B(D, C[0], yM, "Formulas", "charge-balanced", w=w)
    a2 = B(D, C[1], yA, "Candidates", "same formula pattern", w=w)
    a3 = B(D, C[2], yA, "K-Ont ranking", "most similar frameworks first", KO, w=w)
    a4 = B(D, C[3], yA, "Substitute elements", "site by site, rescale cell", ONT, w=w)
    h2 = B(D, C[1], yB, "Hosts", "single-metal Li oxides, same ratio", w=w)
    h3 = B(D, C[2], yB, "K-Ont host ranking", "top hosts kept", KO, w=w)
    h4 = B(D, C[3], yB, "Place metals on host", "supercell + Ewald ordering", ONT, w=w)
    b6 = B(D, C[4], yM, "Bond-length check", "floors from real oxides", SAND, w=w)
    b7 = B(D, C[5], yM, "CHGNet selection", "relax the best, keep the lowest", GREEN, w=w)
    llm = B(D, C[4], yA - 28, "CrystaLLM", "optional proposer", OPT, w=w, h=56, dashed=True)
    xf = C[0] + w + 14
    D.edge([P(f, "r"), (xf, yM + H / 2)], arrow=False)
    D.edge([(xf, yM + H / 2), (xf, yA + H / 2), P(a2, "l")])
    D.edge([(xf, yM + H / 2), (xf, yB + H / 2), P(h2, "l")])
    chain(D, [a2, a3, a4])
    chain(D, [h2, h3, h4])
    xj = C[3] + w + 14
    D.edge([P(a4, "r"), (xj, yA + H / 2), (xj, yM + H / 2 - 12), (C[4], yM + H / 2 - 12)])
    D.edge([P(h4, "r"), (xj, yB + H / 2), (xj, yM + H / 2 + 12), (C[4], yM + H / 2 + 12)])
    D.edge([P(b6, "r"), P(b7, "l")])
    D.edge([P(llm, "b"), P(b6, "t")], dashed=True)
    D.edge([P(pool, "b"), P(a2, "t")])
    D.edge([P(ret, "b"), P(a3, "t")])
    D.edge([P(chg, "b"), P(b7, "t")])
    D.lane(10, 495, 1300, 105, "OUTPUT", style="dashed")
    rk = B(D, C[3], 520, "Ranked structures with provenance", "source framework · K-Ont rank · energy above hull", GREEN, w=w + 218)
    dft = B(D, C[5], 520, "DFT shortlist", "confirmation (in progress)", w=w)
    D.edge([P(b7, "b"), (C[5] + w / 2, 487), (C[3] + (w + 218) / 2, 487), P(rk, "t")])
    D.edge([P(rk, "r"), P(dft, "l")])
    D.save(os.path.join(OUT, "P5_CrystalGen"), "Crystal generation")


def hautier():
    D = Diagram(1320, 300, "", "")
    D.lane(10, 10, 1300, 135, "HAUTIER SUBSTITUTION (2011)", style="dashed")
    chain(D, [B(D, X[0], 58, "New composition", "e.g. NaMnPO₄"), B(D, X[1], 58, "Oxidation states", "must be assigned first", SAND),
              B(D, X[2], 58, "Ion-swap probabilities", "mined from the ICSD", ONT), B(D, X[3], 58, "Rank known structures", "product of swap probabilities", ONT),
              B(D, X[4], 58, "Substitute ions", "predicted structure", ONT)])
    D.lane(10, 155, 1300, 135, "K-ONT TEMPLATE GENERATION", style="dashed")
    chain(D, [B(D, X[0], 203, "New composition", "e.g. NaMnPO₄"), B(D, X[1], 203, "Composition sentence", "no oxidation states needed", KO),
              B(D, X[2], 203, "K-Ont embedding", "ontology + knowledge graph", KO), B(D, X[3], 203, "Rank known structures", "learned similarity of the whole material", KO),
              B(D, X[4], 203, "Substitute + CHGNet", "physics picks the final structure", GREEN)])
    D.save(os.path.join(OUT, "P6_Hautier_vs_KOnt"), "Hautier vs K-Ont")


if __name__ == "__main__":
    for fn in (ont, kont, negatives, retrieval, crystal, hautier):
        fn()
