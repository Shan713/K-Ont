"""Architecture figures for the Phase-II external review report, in the style of the Phase-II review-1 deck
(pastel boxes, coloured dashed layer frames, cylinders for data stores).

    .venv-crystallm\\Scripts\\python docs\\diagrams\\make_report_diagrams.py
    -> docs/diagrams/report/R1_Workflow, R2_System_Architecture, R3_KOnt_Encoder  (.drawio, .svg, .png)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagram_lib import Diagram  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report")
TEAL, YELLOW, PINK, BLUE, PURPLE, GREY = "#3F8F88", "#C08A1E", "#B0305E", "#4A69AA", "#7D5BB0", "#7A7A7A"


def B(D, x, y, w, h, title, sub=(), kind="r_teal", shape="rect", dashed=False, ts=15, bs=13):
    sub = [sub] if isinstance(sub, str) else list(sub)
    return D.box(x, y, w, h, title, sub, kind=kind, tsize=ts, bsize=bs, align="center", valign="middle", shape=shape, dashed=dashed, lw=1.4)


def row(D, boxes, label=None):
    for a, b in zip(boxes, boxes[1:]):
        D.edge([D.P(a, "r"), D.P(b, "l")])


def r1():
    D = Diagram(1040, 340, "", "")
    xs, w, h = (35, 285, 535, 785), 205, 74
    top = [B(D, xs[0], 30, w, h, "battgpt:kg", ["Ontology + populated KG"]),
           B(D, xs[1], 30, w, h, "K-Ont Encoder", ["OnT extended to KG individuals"]),
           B(D, xs[2], 30, w, h, "Framework Retrieval", ["K-Ont ranks known frameworks"]),
           B(D, xs[3], 30, w, h, "Template Generation", ["one-to-one · host-based"])]
    row(D, top)
    bot = [B(D, xs[0], 150, w, h, "MLFF Screening", ["CHGNet · MatterSim relaxation"], "r_pink", dashed=True),
           B(D, xs[1], 150, w, h, "S.U.N. Screening", ["stable · unique · novel"], "r_pink", dashed=True),
           B(D, xs[2], 150, w, h, "DFT Validation", ["first-principles E_hull"], "r_pink", dashed=True),
           B(D, xs[3], 150, w, h, "Electrochemical Analysis", ["voltage · capacity"], "r_pink", dashed=True)]
    row(D, bot)
    tg, ml = top[3], bot[0]
    D.edge([D.P(tg, "b"), (tg["x"] + w / 2, 127), (ml["x"] + w / 2, 127), D.P(ml, "t")], label="bond-checked CIFs", label_at=(660, 127))
    mg = B(D, xs[0], 262, w, 62, "OS-conditioned MatterGen", ["data-driven comparison track"], "r_grey", dashed=True, ts=14, bs=12.5)
    D.edge([D.P(mg, "t"), D.P(ml, "b")], label="same funnel", label_at=(xs[0] + w / 2 + 40, 243))
    for i, (k, t) in enumerate((("r_teal", "knowledge-guided generation (this work)"), ("r_pink", "shared screening and validation"),
                                ("r_grey", "data-driven comparison track (team)"))):
        y = 266 + i * 22
        D.box(300, y, 16, 14, "", [], kind=k, r=1, dashed=(k != "r_teal"))
        D.text(324, y - 2, 420, t, size=13.5, color="#374151")
    return D


def r2():
    D = Diagram(1040, 725, "", "")
    X5, W5, H = (35, 235, 435, 635, 835), 170, 74

    # knowledge layer
    D.lane(15, 15, 1010, 128, "Knowledge Layer", TEAL, style="frame")
    X4, W4 = (40, 300, 560, 820), 185
    k1 = B(D, X4[0], 50, W4, H, "Data Sources", ["Materials Project", "EMMO · BattINFO"], shape="cyl")
    k2 = B(D, X4[1], 50, W4, H, "KG Population", ["select · fetch · analyse", "label · build · validate"])
    k3 = B(D, X4[2], 50, W4, H, "battgpt:kg", ["Ontology + KG", "5.6 M triples"], shape="cyl")
    k4 = B(D, X4[3], 50, W4, H, "Consistency Checks", ["ELK · HermiT", "competency questions"])
    D.edge([D.P(k1, "r"), D.P(k2, "l")], label="raw records", label_at=(272, 70))
    D.edge([D.P(k2, "r"), D.P(k3, "l")], label="RDF triples", label_at=(532, 70))
    D.edge([D.P(k3, "r"), D.P(k4, "l")], label="OWL axioms", label_at=(792, 70))

    # representation layer (K-Ont)
    D.lane(15, 163, 1010, 128, "Representation Layer — K-Ont", YELLOW, style="frame")
    y = 198
    r = [B(D, X5[0], y, W5, H, "Verbaliser", ["individual → “Label: value”", "sentences"], "r_yellow"),
         B(D, X5[1], y, W5, H, "Training Rows", ["TBox axioms · type rows", "relation rows"], "r_yellow"),
         B(D, X5[2], y, W5, H, "K-Ont Trainer", ["OnT losses +", "in-batch negatives"], "r_yellow"),
         B(D, X5[3], y, W5, H, "Retrieval Fine-tune", ["“has the framework of”", "relation"], "r_yellow"),
         B(D, X5[4], y, W5, H, "K-Ont Encoder", ["Poincaré ball", "classes + individuals"], "r_yellow", shape="cyl")]
    row(D, r)
    D.edge([D.P(k3, "b"), (k3["x"] + W4 / 2, 153), (X5[0] + W5 / 2, 153), D.P(r[0], "t")], label="TBox + ABox", label_at=(400, 153))

    # generation layer
    D.lane(15, 311, 1010, 128, "Generation Layer — Knowledge-Guided Templates", PINK, style="frame")
    y = 346
    g = [B(D, X5[0], y, W5, H, "Formula Enumerator", ["charge-balanced", "Li–M–O formulas"], "r_pink"),
         B(D, X5[1], y, W5, H, "Candidate Pool", ["KG templates", "Li–M–O hosts"], "r_pink"),
         B(D, X5[2], y, W5, H, "K-Ont Ranker", ["orders frameworks", "per formula"], "r_pink"),
         B(D, X5[3], y, W5, H, "Structure Builder", ["one-to-one substitution", "host-based (Ewald)"], "r_pink"),
         B(D, X5[4], y, W5, H, "Bond-Floor Check", ["real-oxide floors", "≤ 10% cell stretch"], "r_pink")]
    row(D, g)
    D.edge([D.P(r[4], "b"), (X5[4] + W5 / 2, 301), (X5[2] + W5 / 2, 301), D.P(g[2], "t")], label="framework scores", label_at=(720, 301))

    # validation layer
    D.lane(15, 459, 1010, 128, "Validation Layer", BLUE, style="frame")
    y = 494
    v = [B(D, X5[0], y, W5, H, "MLFF Relaxation", ["CHGNet · MatterSim", "E above hull"], "r_blue"),
         B(D, X5[1], y, W5, H, "S.U.N. Screening", ["stable · unique", "novel"], "r_blue"),
         B(D, X5[2], y, W5, H, "DFT Validation", ["Quantum ESPRESSO", "E_hull ≤ 0.03 eV/atom"], "r_blue"),
         B(D, X5[3], y, W5, H, "Electrochemistry", ["average voltage", "capacity"], "r_blue"),
         B(D, X5[4], y, W5, H, "Candidate Report", ["structures with", "provenance"], "r_blue", shape="cyl")]
    row(D, v)
    D.edge([D.P(g[4], "b"), (X5[4] + W5 / 2, 449), (X5[0] + W5 / 2, 449), D.P(v[0], "t")], label="bond-checked CIFs", label_at=(520, 449))

    # comparison track
    D.lane(15, 607, 1010, 105, "Comparison Track — Data-Driven Generation (team)", PURPLE, style="frame")
    y = 638
    p = [B(D, X5[1], y, W5, 64, "MatterGen Sampling", ["chemical system"], "r_purple", bs=12.5),
         B(D, X5[2], y, W5, 64, "OS Enumeration", ["charge-neutral configs"], "r_purple", bs=12.5),
         B(D, X5[3], y, W5, 64, "OS-Conditioned", ["MatterGen (adapter)"], "r_purple", bs=12.5)]
    row(D, p)
    D.edge([D.P(p[0], "l"), (X5[0] + W5 / 2, y + 32), D.P(v[0], "b")], label="same funnel", label_at=(X5[0] + W5 / 2, 598))
    D.text(X5[4] - 5, y + 12, 190, "structures enter the same screening for a like-for-like comparison", size=12, color="#4B5563")
    return D


def r3():
    D = Diagram(900, 520, "", "")
    kg = B(D, 140, 20, 300, 66, "Populated battery KG", ["battgpt:kg — 5,000 materials"], shape="cyl")
    tb = B(D, 40, 125, 230, 64, "TBox", ["classes + subclass axioms"], "r_grey")
    ab = B(D, 310, 125, 230, 64, "ABox", ["verbalised individuals V(a)"], "r_yellow")
    D.edge([D.P(kg, "b", 0.3), (kg["x"] + 90, 105), (tb["x"] + 115, 105), D.P(tb, "t")])
    D.edge([D.P(kg, "b", 0.7), (kg["x"] + 210, 105), (ab["x"] + 115, 105), D.P(ab, "t")])
    td = B(D, 90, 228, 400, 64, "Training Rows", ["TBox (fixed 15%) + type rows + relation rows"], "r_purple")
    D.edge([D.P(tb, "b"), (tb["x"] + 115, 210), (td["x"] + 110, 210), D.P(td, "t", 0.275)])
    D.edge([D.P(ab, "b"), (ab["x"] + 115, 210), (td["x"] + 290, 210), D.P(td, "t", 0.725)])
    tr = B(D, 90, 328, 400, 64, "OnT Trainer (reused)", ["hierarchy + centripetal losses + in-batch negatives"], "r_grey")
    D.edge([D.P(td, "b"), D.P(tr, "t")])
    ko = B(D, 90, 428, 400, 70, "K-Ont Encoder", ["classes and individuals in one Poincaré ball"], "r_pink")
    D.edge([D.P(tr, "b"), D.P(ko, "t")])
    ft = B(D, 590, 328, 270, 64, "Retrieval Fine-tune", ["learns “has the framework of”"], "r_blue")
    rk = B(D, 590, 428, 270, 70, "Framework Ranker", ["ranks known frameworks", "→ template generation"], "r_pink")
    D.edge([D.P(ko, "r"), (540, ko["y"] + 35), (540, ft["y"] + 32), D.P(ft, "l")])
    D.edge([D.P(ft, "b"), D.P(rk, "t")])
    D.text(590, 150, 270, "Same encoder and losses as OnT; what changes is the data (individuals as sentences) and the negatives.",
           size=12.5, color="#4B5563")
    return D


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, f in (("R1_Workflow", r1), ("R2_System_Architecture", r2), ("R3_KOnt_Encoder", r3)):
        f().save(os.path.join(OUT, name), name.replace("_", " "))
