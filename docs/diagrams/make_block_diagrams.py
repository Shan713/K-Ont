"""Block-style architecture diagrams (the style of the technical-review slide 4.0), as draw.io + SVG + PNG.

    .venv-crystallm/Scripts/python.exe docs/diagrams/make_block_diagrams.py
Writes docs/diagrams/G025_KOnt_Architecture.{drawio,svg,png} and G025_KOnt_Template_Generation_Blocks.{drawio,svg,png}.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagram_lib import Diagram, INK  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, STEP = 250, 70, 315
X = [60 + i * STEP for i in range(8)]


def B(D, col, y, title, sub, kind="b_grey", w=W, h=H, thick=False, dashed=False, x=None):
    return D.box(X[col] if x is None else x, y, w, h, title, ["^" + s for s in ([sub] if isinstance(sub, str) else sub)], kind, tsize=14, bsize=12,
                 align="center", valign="middle", r=1, lw=2.6 if thick else 1.3, dashed=dashed)


def legend(D, y, items, x0=60):
    x = x0
    for label, kind, thick in items:
        D.box(x, y, 26, 16, "", [], kind, r=1, lw=2.6 if thick else 1.3)
        D.text(x + 34, y + 0.5, 260, label, 12, "reg", INK)
        x += 34 + len(label) * 6.6 + 34


# =====================================================================================================================
def kont():
    D = Diagram(2010, 1290, "K-Ont architecture", "Ontology Transformer (OnT) extended to knowledge-graph individuals: one shared encoder places classes and materials in a Poincaré ball")
    P = D.P
    top_mid = lambda b: P(b, "t")

    # inputs
    D.lane(30, 100, 1950, 130, "INPUTS", style="dashed")
    ont = B(D, 0, 135, "battGPT ontology (TBox)", "32 classes · subclass and ∃ axioms")
    kg = B(D, 2, 135, "Knowledge graph (ABox)", "5,000 materials · 5.6 M triples")
    st = B(D, 4, 135, "OnT-MiniLM-L12-galen", "published OnT start weights", "b_teal")

    # training data
    D.lane(30, 250, 1950, 300, "TRAINING-DATA CONSTRUCTION", style="dashed")
    t1 = B(D, 0, 290, "DeepOnto verbaliser", "axioms → English", "b_teal")
    t2 = B(D, 1, 290, "TBox rows", "C ⊑ D,   C ⊑ ∃r.D", "b_teal")
    a1 = B(D, 0, 450, "Extract", "RDF → one record per material", "b_navy", thick=True)
    a2 = B(D, 1, 450, "Verbalise", "“Label: value” sentence", "b_navy", thick=True)
    a3 = B(D, 2, 450, "Split", "3,982 train · 1,018 held out", "b_navy", thick=True)
    a4 = B(D, 3, 450, "Individual rows", "x ⊑ C,   x ⊑ ∃r.y", "b_navy", thick=True)
    mg = B(D, 4, 370, "Merge", "TBox rows fixed at 15%", "b_navy", thick=True)
    D.edge([P(ont, "b"), P(t1, "t")])
    D.edge([P(kg, "b"), (X[2] + W / 2, 420), (X[0] + W / 2, 420), P(a1, "t")])
    for a, b in ((t1, t2), (a1, a2), (a2, a3), (a3, a4)):
        D.edge([P(a, "r"), P(b, "l")])
    D.edge([P(t2, "r"), (X[4] + W / 2, 325), P(mg, "t")])
    D.edge([P(a4, "r"), (X[4] + W / 2, 485), P(mg, "b")])

    # model
    D.lane(30, 570, 1950, 230, "MODEL — ONE SET OF WEIGHTS FOR CLASSES, INDIVIDUALS AND RELATIONS", style="dashed")
    e1 = B(D, 0, 610, "Tokeniser", "WordPiece · ≤ 256 tokens", "b_teal")
    e2 = B(D, 1, 610, "MiniLM-L12", "12 layers · d = 384", "b_teal")
    e3 = B(D, 2, 610, "Mean pooling", "x ∈ ℝ³⁸⁴", "b_teal")
    e4 = B(D, 3, 610, "Poincaré ball", "curvature c = 1/384", "b_teal")
    r1 = B(D, 0, 712, "Relation name", "e.g. “has structure”", "b_grey")
    r2 = B(D, 1, 712, "Relation encoder", "Linear 384 → 193", "b_teal")
    r3 = B(D, 2, 712, "Rotation R_θ", "point for ∃r.C", "b_teal")
    for a, b in ((e1, e2), (e2, e3), (e3, e4), (r1, r2), (r2, r3)):
        D.edge([P(a, "r"), P(b, "l")])
    D.edge([P(mg, "r"), (X[5] + 60, 405), (X[5] + 60, 560), (X[0] + W / 2, 560), P(e1, "t")], "training rows", label_at=(X[5] + 60, 480))
    D.edge([P(st, "r"), (X[5] + 110, 170), (X[5] + 110, 600), (X[1] + W / 2, 600), P(e2, "t")], "initial weights", dashed=True, label_at=(X[5] + 110, 260))

    # objective
    D.lane(30, 820, 1950, 150, "TRAINING OBJECTIVE", style="dashed")
    o = [B(D, 0, 858, "Clustering loss", "child on its parent's branch", "b_teal"),
         B(D, 1, 858, "Centripetal loss", "parent nearer the centre", "b_teal"),
         B(D, 2, 858, "Existence loss", "x close to R_θ(y)", "b_teal"),
         B(D, 3, 858, "In-batch contrast", "another row's target as negative", "b_navy", thick=True)]
    tot = B(D, 4, 858, "Total loss", "sum · 3 epochs · batch 32", "b_teal")
    D.edge([P(e4, "b"), P(o[3], "t")], "x, p, n")
    D.edge([P(r3, "b"), P(o[2], "t")], "R_θ(y)")
    for b in o:
        D.edge([P(b, "b"), (P(b, "b")[0], 945)], arrow=False)
    D.edge([(X[0] + W / 2, 945), (X[4] + W / 2, 945), P(tot, "b")])

    # scoring and outputs
    D.lane(30, 990, 1950, 260, "SCORING AND OUTPUTS", style="dashed")
    outs = [B(D, 0, 1028, "Typing", "32 class names"), B(D, 1, 1028, "Structure family", "9 families"),
            B(D, 2, 1028, "Battery role", "cathode / anode"), B(D, 3, 1028, "Own crystal", "1,018 held-out crystals")]
    sc = B(D, 4, 1028, "Subsumption score", "−[d(x,C) + λ(‖C‖ − ‖x‖)]", "b_teal")
    D.edge([P(tot, "r"), (X[5] + 30, 893), (X[5] + 30, 1012), (X[4] + W / 2, 1012), P(sc, "t")], "trained encoder", label_at=(X[5] + 30, 955))
    D.edge([P(sc, "b"), (X[4] + W / 2, 1116)], arrow=False)
    D.edge([(X[0] + W / 2, 1116), (X[4] + W / 2, 1116)], arrow=False)
    for b in outs:
        D.edge([(P(b, "b")[0], 1116), P(b, "b")])
    ev = B(D, 0, 1150, "Held-out evaluation", "untrained OnT scored on the same sentences", "b_sand", w=W + STEP)
    rf = B(D, 4, 1150, "Retrieval fine-tune", "“has the framework of” + retention", "b_navy", thick=True)
    kr = B(D, 5, 1150, "K-Ont retriever", "→ template generation", "b_green", thick=True)
    D.edge([(X[4] + W / 2, 1116), P(rf, "t")])
    D.edge([P(rf, "r"), P(kr, "l")])
    D.edge([(X[1] + W / 2, 1116), (X[1] + W / 2, 1132), (X[0] + (W + STEP) / 2, 1132), P(ev, "t")], arrow=True)

    legend(D, 1262, [("OnT component (unchanged)", "b_teal", False), ("Added in K-Ont", "b_navy", True), ("Data", "b_grey", False),
                     ("Evaluation", "b_sand", False), ("Output used downstream", "b_green", True)])
    D.save(os.path.join(HERE, "G025_KOnt_Architecture"), "K-Ont architecture")


# =====================================================================================================================
def template():
    D = Diagram(2560, 880, "K-Ont template generation", "K-Ont chooses known frameworks; chemistry rules build and check structures; CHGNet selects")
    P = D.P
    D.lane(30, 100, 2500, 130, "PREPARED ONCE", style="dashed")
    rules = B(D, 0, 135, "Oxidation-state rules", "Li⁺ Al³⁺ Fe²⁺·³⁺ Mn²⁺–⁴⁺ Ni²⁺·³⁺ V³⁺–⁵⁺")
    pool = B(D, 1, 135, "Known-structure pool", "10,267 Materials Project structures")
    ret = B(D, 2, 135, "K-Ont retriever", "“has the framework of”", "b_navy", thick=True)
    chg = B(D, 6, 135, "CHGNet", "machine-learned force field", "b_green")
    hull = B(D, 7, 135, "MP convex hull", "2,566 reference entries")

    D.lane(30, 250, 2500, 440, "PER SYSTEM  (e.g. Li–Al–V–O)", style="dashed")
    yA, yM, yB = 312, 430, 560
    D.text(X[1] + W / 2 + 12, yA - 24, 900, "Path A · one-to-one template", 12, "bold", "#4B5563")
    D.text(X[1] + W / 2 + 12, yB - 24, 900, "Path B · host-based template (mixed-site)", 12, "bold", "#4B5563")
    b1 = B(D, 0, yM, "B1  Formulas", "charge-balanced")
    a2 = B(D, 1, yA, "B2  Candidates", "same anonymous formula")
    a3 = B(D, 2, yA, "B3  K-Ont ranking", "cosine · top 30", "b_navy", thick=True)
    a4 = B(D, 3, yA, "B4  Element pairing", "by amount, electronegativity", "b_teal")
    a5 = B(D, 4, yA, "Substitute + rescale", "V′ = V · Σr′³ / Σr³", "b_teal")
    h2 = B(D, 1, yB, "B2  Hosts", "same Li : M : O ratio (254 hosts)")
    h3 = B(D, 2, yB, "B3  K-Ont host ranking", "cosine · top 3", "b_navy", thick=True)
    h4 = B(D, 3, yB, "B5  Supercell", "most compact cell that fits", "b_teal")
    h5 = B(D, 4, yB, "Ewald ordering", "min qᵀ F q over site orders", "b_teal")
    llm = B(D, 5, yA, "CrystaLLM", "optional proposer", "b_slate", dashed=True)
    b6 = B(D, 5, yM, "B6  Bond check", "real-oxide floors · ≤ 10% strain", "b_sand")
    b7a = B(D, 6, yM, "B7  CHGNet single point", "e₀ for every candidate", "b_green")
    b7b = B(D, 7, yM, "Relax top 3, keep lowest", "fmax 0.1 eV/Å · min e₁", "b_green", thick=True)
    xf = X[0] + W + 32
    D.edge([P(b1, "r"), (xf, yM + H / 2)], arrow=False)
    D.edge([(xf, yM + H / 2), (xf, yA + H / 2), P(a2, "l")])
    D.edge([(xf, yM + H / 2), (xf, yB + H / 2), P(h2, "l")])
    for a, b in ((a2, a3), (a3, a4), (a4, a5), (h2, h3), (h3, h4), (h4, h5), (b6, b7a), (b7a, b7b)):
        D.edge([P(a, "r"), P(b, "l")])
    xj = X[4] + W + 32
    D.edge([P(a5, "r"), (xj, yA + H / 2), (xj, yM + H / 2 - 12), (X[5], yM + H / 2 - 12)])
    D.edge([P(h5, "r"), (xj, yB + H / 2), (xj, yM + H / 2 + 12), (X[5], yM + H / 2 + 12)])
    D.edge([P(llm, "b"), P(b6, "t")], dashed=True)
    D.edge([P(rules, "b", 0.85), P(b1, "t", 0.85)])
    D.edge([P(pool, "b"), P(a2, "t")])
    D.edge([P(ret, "b"), P(a3, "t")])
    D.edge([P(chg, "b"), P(b7a, "t")])
    D.edge([P(hull, "b"), P(b7b, "t")])

    D.lane(30, 710, 2500, 130, "OUTPUT", style="dashed")
    rk = B(D, 5, 745, "Ranked structures with provenance", "source framework · K-Ont rank · energy · E above hull", "b_green", w=W + STEP)
    dft = B(D, 7, 745, "DFT shortlist", "top ~100 (planned)")
    D.edge([P(b7b, "b"), (X[7] + W / 2, 725), (X[5] + (W + STEP) / 2, 725), P(rk, "t")])
    D.edge([P(rk, "r"), P(dft, "l")])
    legend(D, 852, [("Added in K-Ont", "b_navy", True), ("Chemistry rule", "b_teal", False), ("Physics (CHGNet)", "b_green", False),
                    ("Check", "b_sand", False), ("Optional", "b_slate", False), ("Data / resource", "b_grey", False)])
    D.save(os.path.join(HERE, "G025_KOnt_Template_Generation_Blocks"), "K-Ont template generation")


if __name__ == "__main__":
    kont()
    template()
