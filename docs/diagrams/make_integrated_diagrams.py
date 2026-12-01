"""Integrated K-Ont + MatterGen architecture for the Phase-II external review (replaces the earlier
KG-guided CrystaLLM -> formula extraction -> MatterGen + adapter chain), in the Phase-II review-1 deck style.

    .venv-crystallm\\Scripts\\python docs\\diagrams\\make_integrated_diagrams.py
    -> docs/diagrams/report/I1_Integrated_Workflow, I2_Integrated_Architecture  (.drawio, .svg, .png)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagram_lib import Diagram  # noqa: E402
from make_report_diagrams import B, OUT, row, TEAL, YELLOW, PINK, BLUE, PURPLE  # noqa: E402


def i1():
    """Overview strip: knowledge-guided path (teal) and downstream generation & validation (pink, dashed)."""
    D = Diagram(1110, 400, "", "")
    w, h = 165, 74
    kg = B(D, 20, 30, w, h, "battgpt:kg", ["Ontology + populated KG"])
    ko = B(D, 205, 30, w, h, "K-Ont Encoder", ["OnT extended to", "KG individuals"])
    tg = B(D, 390, 30, w, h, "K-Ont Template", ["Generator", "(stable, on-target)"])
    row(D, [kg, ko, tg])
    fx = B(D, 205, 175, w, h, "Formula & OS", ["Extraction", "from K-Ont S.U.N."], "r_pink", dashed=True)
    mg = B(D, 390, 175, w, h, "MatterGen +", ["OS Adapter", "(creative CSP)"], "r_pink", dashed=True)
    ad = B(D, 390, 300, w, 72, "Adapter Fine-tuning", ["OS-labelled K-Ont S.U.N.", "+ MP Li–TM–O"], "r_pink", dashed=True, ts=14, bs=12.5)
    row(D, [fx, mg])
    D.edge([D.P(ad, "t"), D.P(mg, "b")])
    su = B(D, 600, 102, w, h, "MLFF S.U.N.", ["Screening", "(MatterSim)"], "r_pink", dashed=True)
    df = B(D, 795, 102, 125, h, "DFT", ["Validation", "E_hull ≤ 0.03"], "r_pink", dashed=True)
    ec = B(D, 945, 102, 150, h, "Electrochemistry", ["& Synthesis", "voltage · capacity · XRD"], "r_pink", dashed=True, ts=14, bs=12)
    D.edge([D.P(tg, "r"), (580, tg["y"] + 37), (580, su["y"] + 22), (su["x"], su["y"] + 22)])
    D.edge([D.P(mg, "r"), (580, mg["y"] + 37), (580, su["y"] + 52), (su["x"], su["y"] + 52)])
    D.edge([D.P(su, "r"), D.P(df, "l")])
    D.edge([D.P(df, "r"), D.P(ec, "l")])
    # feedback from S.U.N.: formulas + oxidation states to MatterGen, labelled structures to the adapter
    D.edge([D.P(su, "b", 0.35), (su["x"] + 0.35 * w, 386), (120, 386), (120, fx["y"] + 37), D.P(fx, "l")], dashed=True,
           label="S.U.N. formulas + oxidation states", label_at=(300, 386))
    D.edge([D.P(su, "b", 0.7), (su["x"] + 0.7 * w, 333), D.P(ad, "r")], dashed=True, label="training data", label_at=(640, 333))
    for i, (k, t) in enumerate((("r_teal", "knowledge-guided path"), ("r_pink", "downstream generation & validation"))):
        y = 262 + i * 24
        D.box(800, y, 16, 14, "", [], kind=k, r=1, dashed=(k != "r_teal"))
        D.text(824, y - 2, 290, t, size=13.5, color="#374151")
    return D


def i2():
    """Layered component view (knowledge -> representation -> generation -> screening -> diffusion -> validation)."""
    D = Diagram(1130, 845, "", "")
    X5, W5, H = (35, 235, 435, 635, 835), 170, 74

    D.lane(15, 15, 1010, 128, "Knowledge Layer", TEAL, style="frame")
    X4, W4 = (40, 300, 560, 820), 185
    k1 = B(D, X4[0], 50, W4, H, "Data Sources", ["Materials Project", "EMMO · BattINFO"], shape="cyl")
    k2 = B(D, X4[1], 50, W4, H, "KG Population", ["select · fetch · analyse", "label · build · validate"])
    k3 = B(D, X4[2], 50, W4, H, "battgpt:kg", ["Ontology + KG", "5.6 M triples"], shape="cyl")
    k4 = B(D, X4[3], 50, W4, H, "Consistency Checks", ["ELK · HermiT", "competency questions"])
    D.edge([D.P(k1, "r"), D.P(k2, "l")], label="raw records", label_at=(272, 70))
    D.edge([D.P(k2, "r"), D.P(k3, "l")], label="RDF triples", label_at=(532, 70))
    D.edge([D.P(k3, "r"), D.P(k4, "l")], label="OWL axioms", label_at=(792, 70))

    D.lane(15, 163, 1010, 128, "Representation Layer — K-Ont", YELLOW, style="frame")
    y = 198
    r = [B(D, X5[0], y, W5, H, "Verbaliser", ["individual → “Label: value”", "sentences"], "r_yellow"),
         B(D, X5[1], y, W5, H, "Training Rows", ["TBox axioms · type rows", "relation rows"], "r_yellow"),
         B(D, X5[2], y, W5, H, "K-Ont Trainer", ["OnT losses +", "in-batch negatives"], "r_yellow"),
         B(D, X5[3], y, W5, H, "Retrieval Fine-tune", ["“has the framework of”", "relation"], "r_yellow"),
         B(D, X5[4], y, W5, H, "K-Ont Encoder", ["Poincaré ball", "classes + individuals"], "r_yellow", shape="cyl")]
    row(D, r)
    D.edge([D.P(k3, "b"), (k3["x"] + W4 / 2, 153), (X5[0] + W5 / 2, 153), D.P(r[0], "t")], label="TBox + ABox", label_at=(400, 153))

    D.lane(15, 311, 1010, 128, "Knowledge-Guided Generation — K-Ont Templates", PINK, style="frame")
    y = 346
    g = [B(D, X5[0], y, W5, H, "Formula Enumerator", ["charge-balanced", "Li–M–O formulas"], "r_pink"),
         B(D, X5[1], y, W5, H, "Candidate Pool", ["KG templates", "Li–M–O hosts"], "r_pink"),
         B(D, X5[2], y, W5, H, "K-Ont Ranker", ["orders frameworks", "per formula"], "r_pink"),
         B(D, X5[3], y, W5, H, "Structure Builder", ["one-to-one substitution", "host-based (Ewald)"], "r_pink"),
         B(D, X5[4], y, W5, H, "Bond-Floor Check", ["real-oxide floors", "≤ 10% cell stretch"], "r_pink")]
    row(D, g)
    D.edge([D.P(r[4], "b"), (X5[4] + W5 / 2, 301), (X5[2] + W5 / 2, 301), D.P(g[2], "t")], label="framework scores", label_at=(720, 301))

    D.lane(15, 459, 1010, 128, "Screening Layer — shared by both generators", BLUE, style="frame")
    y = 494
    s = [B(D, X5[0], y, W5, H, "MatterSim", ["relaxation", "E above hull"], "r_blue"),
         B(D, X5[1], y, W5, H, "S.U.N. Screening", ["stable · unique", "novel"], "r_blue"),
         B(D, X5[2], y, W5, H, "DFT Validation", ["E_hull ≤ 0.03 eV/atom", "(a few compositions)"], "r_blue"),
         B(D, X5[3], y, W5, H, "Electrochemistry", ["average voltage", "capacity"], "r_blue"),
         B(D, X5[4], y, W5, H, "Synthesis & XRD", ["selected candidates"], "r_blue", shape="cyl")]
    row(D, s)
    D.edge([D.P(g[4], "b"), (X5[4] + W5 / 2, 449), (X5[0] + W5 / 2, 449), D.P(s[0], "t")])

    D.lane(15, 607, 1010, 170, "Diffusion Generation Layer — OS-Conditioned MatterGen", PURPLE, style="frame")
    y = 645
    p = [B(D, X5[0], y, W5, H, "MatterGen Sampling", ["target chemical", "system"], "r_purple"),
         B(D, X5[1], y, W5, H, "Formula & OS", ["enumeration", "(charge-neutral)"], "r_purple"),
         B(D, X5[2], y, W5, H, "Adapter Training Set", ["MP Li–TM–O", "+ K-Ont S.U.N."], "r_purple", ts=14),
         B(D, X5[3], y, W5, H, "Adapter Fine-tuning", ["frozen GemNet", "+ OS adapters"], "r_purple"),
         B(D, X5[4], y, W5, H, "OS-Conditioned", ["MatterGen (CSP)", "p(M | F, o)"], "r_purple")]
    D.edge([D.P(p[0], "r"), D.P(p[1], "l")])
    row(D, p[2:])
    # K-Ont S.U.N. -> formula/OS enumeration (seeding) and -> adapter training set (labelled structures)
    sun = s[1]
    D.edge([D.P(sun, "b", 0.4), D.P(p[1], "t", 0.4)], label="K-Ont S.U.N. formulas", label_at=(X5[1] + 0.4 * W5, 625), dashed=True)
    D.edge([D.P(sun, "b", 0.85), (X5[1] + 0.85 * W5, 597), (X5[2] + W5 / 2, 597), D.P(p[2], "t")], label="labelled structures", label_at=(X5[2] + W5 / 2 + 20, 597), dashed=True)
    # conditions -> MatterGen (routed under the row)
    D.edge([D.P(p[1], "b"), (X5[1] + W5 / 2, 752), (X5[4] + W5 / 2, 752), D.P(p[4], "b")], label="target formula + oxidation states (F, o)", label_at=(560, 752))
    # MatterGen structures -> back to MatterSim relaxation (right margin, then along the 449 channel)
    D.edge([D.P(p[4], "r"), (1060, y + 37), (1060, 449), (X5[0] + W5 / 2, 449), D.P(s[0], "t")], label="MatterGen structures", label_at=(1065, 560))
    D.edge([(40, 808), (100, 808)], arrow=False)
    D.text(108, 799, 300, "main pipeline", size=12.5, color="#374151")
    D.edge([(330, 808), (390, 808)], arrow=False, dashed=True)
    D.text(398, 799, 420, "coupling of the two generators", size=12.5, color="#374151")
    return D


def i3():
    """Template construction: one-to-one substitution and host-based metal ordering."""
    D = Diagram(1060, 330, "", "")
    D.lane(15, 15, 1030, 140, "One-to-one template (formula pattern exists in the KG)", TEAL, style="frame")
    y, w, h = 52, 185, 84
    a = [B(D, 30, y, w, h, "Target formula", ["e.g. Li3Al3V2O10", "pattern A3B3C2D10"], ts=14, bs=12),
         B(D, 235, y, w, h, "Candidates", ["KG materials with the", "same formula pattern"], ts=14, bs=12),
         B(D, 440, y, w, h, "K-Ont ranking", ["composition-only query", "vs full descriptions"], "r_yellow", ts=14, bs=12),
         B(D, 645, y, w, h, "Substitution", ["elements matched by amount,", "then electronegativity"], "r_pink", ts=14, bs=12),
         B(D, 850, y, w, h, "Checks", ["composition, clashes,", "bond floors"], "r_blue", ts=14, bs=12)]
    row(D, a)
    D.lane(15, 175, 1030, 140, "Host-based template (multi-metal formula, no pattern match)", PURPLE, style="frame")
    y = 212
    b = [B(D, 30, y, w, h, "Target formula", ["2-5 metals", "e.g. Li-Al-Fe-Mn-Ni-O"], ts=14, bs=12),
         B(D, 235, y, w, h, "Host frameworks", ["single-metal Li-M-O", "oxides, ranked by K-Ont"], "r_yellow", ts=14, bs=12),
         B(D, 440, y, w, h, "HNF supercell", ["smallest cells whose metal", "sites fit the formula"], "r_purple", ts=14, bs=12),
         B(D, 645, y, w, h, "Metal ordering", ["heuristic search for low", "Ewald energy"], "r_pink", ts=14, bs=12),
         B(D, 850, y, w, h, "Checks", ["composition, clashes,", "bond floors"], "r_blue", ts=14, bs=12)]
    row(D, b)
    return D


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, f in (("I1_Integrated_Workflow", i1), ("I2_Integrated_Architecture", i2), ("I3_Template_Mechanism", i3)):
        f().save(os.path.join(OUT, name), name.replace("_", " "))
