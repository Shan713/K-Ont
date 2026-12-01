"""Experiment A slides (python-pptx), numbers read from data/expA/summary.json.
    python expA/make_slides.py   ->  deliverables/G025_KOnt_ExperimentA.pptx
"""
import json
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(HERE, "data", "expA", "summary.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "deliverables", "G025_KOnt_ExperimentA.pptx")

NAVY, INK, MUTED, LINE, BG = RGBColor(0x1E, 0x27, 0x61), RGBColor(0x1F, 0x23, 0x2B), RGBColor(0x5B, 0x63, 0x70), RGBColor(0xD9, 0xDD, 0xE3), RGBColor(0xFF, 0xFF, 0xFF)
ARMC = {"ont0": RGBColor(0xB4, 0xBC, 0xC8), "ont": RGBColor(0x7F, 0x8A, 0x99), "bx": RGBColor(0xE0, 0x8A, 0x3C), "kont": RGBColor(0x1E, 0x5A, 0xA8)}
ARMS = [("ont0/desc", "OnT released"), ("ont/desc", "OnT TBox-trained"), ("bx/name", "OnT + Box2EL rewrite"), ("kont/desc", "K-Ont")]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    lines = s if isinstance(s, list) else [s]
    for k, ln in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
        p.space_after = Pt(6)
    return tb


def slide(title, lead=None):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.35, 12.1, 0.8, title, 26, True, NAVY)
    if lead:
        text(s, 0.6, 1.1, 12.1, 0.6, lead, 16, False, MUTED)
    text(s, 0.6, 7.0, 12.1, 0.35, "Experiment A · code expA/ · BUILD_LOG Step 80 · MRR, 3 seeds, paired bootstrap 95%", 10, False, MUTED)
    return s


def table(s, x, y, w, rows, widths, size=12, head=True):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.36 * len(rows))).table
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = str(v)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if (head and i == 0) else (RGBColor(0xF3, 0xF5, 0xF8) if i % 2 else BG)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name = Pt(size), "Calibri"
                    r.font.color.rgb = BG if (head and i == 0) else INK
                    r.font.bold = (head and i == 0) or (v and str(v).startswith("**"))
                    r.text = r.text.replace("**", "")
    return t


def m(ds, key, arm):
    return S[ds][key].get(arm, {}).get("MRR")


def d(ds, key, base):
    v = S[ds][key].get(f"kont-minus-{base}")
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" if v else ""


# 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, 0.8, 2.2, 11.5, 1.2, "Experiment A: OnT's own benchmark, extended to individuals", 38, True, BG)
text(s, 0.8, 4.0, 11.5, 1.5, ["Does K-Ont place individuals in the ontology better than OnT, and better than OnT with the ABox rewritten as Box2EL proposes?",
                              "5 datasets · 3 models · 3 seeds · seen and unseen individuals · OnT's tasks, score and metrics"], 18, False, RGBColor(0xCA, 0xDC, 0xFC))

# 2 design
s = slide("Same start, same budget; only the way individuals enter differs",
          "Every model starts from OnT-MiniLM-L12-galen, with the same batch, TBox replay, optimiser steps, learning-rate schedule and seeds.")
table(s, 0.6, 1.8, 12.1, [
    ["Model", "How an individual enters training", "Input at test"],
    ["OnT released", "Not trained here (the published checkpoint)", "description"],
    ["OnT TBox-trained", "Never: trained on the dataset's class axioms only", "description"],
    ["OnT + Box2EL rewrite", "C(a) → {a} ⊑ C, r(a,b) → {a} ⊑ ∃r.{b}; {a} named by its label; OnT's own row rules", "name"],
    ["K-Ont", "The same facts, {a} = its description; sibling negatives; relations as rotation rows", "description"]], [2.6, 7.5, 2.0], 13)
text(s, 0.6, 4.1, 5.9, 2.8, ["Tasks (ranked by OnT's subsumption score, filtered)",
                             "T1 type prediction · T2 relation prediction r(a, ?) · T3 type inference (classes held only through the hierarchy) · T4 OnT's GALEN benchmark",
                             "Settings: seen (facts held out) · unseen individuals · unseen classes (DBpedia)"], 14)
text(s, 6.8, 4.1, 5.9, 2.8, ["Fairness rules",
                             "Descriptions never contain a test answer (type and target relation lines removed)",
                             "λ and the relation scorer chosen per model on validation individuals",
                             "Every model also scored with the other input (reported)"], 14)

# 3 headline chart
cats = [("dbpedia", "T1|unseen", "DBpedia type,\nunseen individuals"), ("dbpedia", "T1|unseen_class", "DBpedia type,\nunseen classes"),
        ("wordnet", "T1|unseen", "WordNet type,\nunseen"), ("wordnet", "T2|unseen", "WordNet part-of,\nunseen"), ("battery", "T2|unseen", "Battery relations,\nunseen")]
s = slide("Unseen individuals: K-Ont reads the description, the rewrite only a name",
          "MRR, higher is better. K-Ont minus rewrite: DBpedia +0.59 and +0.43, WordNet +0.35 and +0.37, battery +0.017; every interval excludes zero.")
cd = CategoryChartData()
cd.categories = [c[2] for c in cats]
for arm, lab in ARMS:
    cd.add_series(lab, [m(ds, k, arm) for ds, k, _ in cats])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.8), Inches(12.1), Inches(5.1), cd).chart
ch.has_legend, ch.legend.position, ch.legend.include_in_layout = True, XL_LEGEND_POSITION.TOP, False
ch.legend.font.size = Pt(12)
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 1.0, 0.0
ch.value_axis.has_major_gridlines = True
ch.value_axis.major_gridlines.format.line.color.rgb = LINE
ch.value_axis.tick_labels.font.size = ch.category_axis.tick_labels.font.size = Pt(11)
for ser, (arm, _) in zip(ch.series, ARMS):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = ARMC[arm.split("/")[0]]
    if arm == "kont/desc":
        ser.data_labels.show_value = True
        ser.data_labels.number_format, ser.data_labels.number_format_is_linked = "0.00", False
        ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        ser.data_labels.font.size, ser.data_labels.font.bold = Pt(11), True
ch.plots[0].gap_width, ch.plots[0].overlap = 60, -5

# 4 full table
rows = [["Dataset · task · setting", "OnT released", "OnT TBox", "Rewrite", "K-Ont", "K-Ont − rewrite [95%]"]]
for ds, key, lab in [("dbpedia", "T1|unseen", "DBpedia · type · unseen"), ("dbpedia", "T1|unseen_class", "DBpedia · type · unseen classes"),
                     ("dbpedia", "T3|unseen", "DBpedia · inference · unseen"), ("wordnet", "T1|seen", "WordNet · type · seen"),
                     ("wordnet", "T2|seen", "WordNet · part-of · seen"), ("aifb", "T1|unseen", "AIFB · type · unseen"),
                     ("aifb", "T2|seen", "AIFB · relation · seen"), ("aifb", "T3|unseen", "AIFB · inference · unseen"),
                     ("mutag", "T2|unseen", "MUTAG · has-structure · unseen"), ("battery", "T2|seen", "Battery · relations · seen")]:
    v = [m(ds, key, a) for a, _ in ARMS]
    best = max(v)
    rows.append([lab] + [("**" if x == best else "") + f"{x:.3f}" for x in v] + [d(ds, key, "bx")])
s = slide("Five datasets: wins on text, ties where names suffice, one gap")
table(s, 0.6, 1.3, 12.1, rows, [3.6, 1.5, 1.4, 1.4, 1.4, 2.8], 13)
text(s, 0.6, 5.5, 12.1, 1.4, ["Best value in bold. Full table (19 query sets, H@10, both inputs per model): data/expA/report.md.",
                              "Gap: DBpedia type inference (ancestor classes) — OnT trained on the TBox alone 0.72 vs K-Ont 0.40; K-Ont still beats the rewrite (+0.15) and released OnT (+0.04)."], 13, False, MUTED)

# 5 GALEN + reading
G = S.get("galen", {})
def gl(task, nm):
    r = G.get(f"{task} | {nm}", {}).get("results", {}).get("sentence_combined")
    return r["MRR"] if r else None
s = slide("OnT's own job survives: GALEN prediction kept by every arm",
          "OnT's GALEN benchmark and evaluator; one seed-0 model per arm per dataset; λ on GALEN validation.")
gr = [["Model", "prediction MRR", "inference MRR"], ["OnT released", f"{gl('prediction', 'ont0'):.3f}", f"{gl('inference', 'ont0'):.3f}"]]
for arm, lab in (("ont", "OnT TBox-trained"), ("bx", "OnT + rewrite"), ("kont", "K-Ont")):
    pv = [gl("prediction", f"{ds}/{arm}_s0") for ds in ("dbpedia", "wordnet", "aifb", "mutag", "battery")]
    iv = [gl("inference", f"{ds}/{arm}_s0") for ds in ("dbpedia", "wordnet", "aifb", "mutag", "battery")]
    pv, iv = [x for x in pv if x is not None], [x for x in iv if x is not None]
    gr.append([f"{lab} (5 models)", f"{min(pv):.3f} – {max(pv):.3f}", f"{min(iv):.3f} – {max(iv):.3f}"])
table(s, 0.6, 1.8, 7.2, gr, [3.0, 2.1, 2.1], 14)
text(s, 8.2, 1.8, 4.5, 4.8, ["Reading",
                             "Prediction: all trained models stay within 0.02 of released OnT.",
                             "Inference is low for every model by OnT's protocol: unfiltered ranking, with the query concept among its own candidates (nf1 H@1 = 0 for all). K-Ont loses some (0.008–0.027 vs 0.022), as in Step 49.",
                             ], 14)
FU = [(k, v) for k, v in S.get("dbpedia", {}).items() if "kanc/desc" in v]
if FU:
    s = slide("Follow-up: ancestor rows close the DBpedia inference gap",
              "K-Ont + one training row per entailed ancestor class (the reasoner's closure); same step budget; 3 seeds.")
    rows = [["DBpedia query set", "OnT TBox-trained", "K-Ont", "K-Ont + ancestor rows", "+ancestors − TBox-trained [95%]"]]
    lab = {"T1|unseen": "type prediction · unseen", "T1|unseen_class": "type prediction · unseen classes", "T3|unseen": "type inference · unseen",
           "T3|seen": "type inference · seen (stated in training for this arm)"}
    for k, v in FU:
        x = v.get("kanc-minus-ont")
        rows.append([lab.get(k, k), f"{v['ont/desc']['MRR']:.3f}", f"{v['kont/desc']['MRR']:.3f}", f"{v['kanc/desc']['MRR']:.3f}",
                     f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" if x else ""])
    table(s, 0.6, 1.8, 12.1, rows, [4.3, 1.8, 1.4, 2.2, 2.4], 13)
    gp = [gl("prediction", f"dbpedia/{a}_s0") for a in ("ont", "kont", "kanc")]
    text(s, 0.6, 4.2, 12.1, 2.6, ["Reading",
                                  "The gap was in the training rows, not the encoder: with the reasoner's closure K-Ont matches OnT on ancestor classes (0.74 vs 0.72, H@10 100%) and keeps a +0.65 lead on direct types.",
                                  "Cost: −0.02 on direct types (0.93 → 0.91), −0.07 on unseen classes (0.77 → 0.70), GALEN prediction %.3f vs %.3f (K-Ont) and %.3f (OnT TBox-trained), seed 0." % (gp[2], gp[1], gp[0]),
                                  "Recipe: add closure rows when ancestor recall matters."], 14)


# 7 final recipe across all datasets: K-Ont + ancestor rows vs the strongest baseline and vs plain K-Ont
import numpy as np


def _boot(d, n=2000):
    g = np.random.default_rng(0)
    b = [d[g.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def _fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


rows = [["Dataset · task · setting", "Best baseline", "K-Ont", "K-Ont + ancestors", "vs best baseline [95%]", "vs K-Ont [95%]"]]
LAB = {"T1": "type", "T2": "relation", "T3": "inference"}
wins = ties = losses = 0
for ds in ("dbpedia", "wordnet", "aifb", "mutag", "battery"):
    R = json.load(open(os.path.join(HERE, "data", "expA", ds, "results.json")))
    def rr(arm, mode, key):
        ks = [k for k in R if (k == arm if arm == "ont0" else k.startswith(arm + "_s")) and key in R[k][mode]]
        return np.array([R[k][mode][key]["_rr"] for k in ks]).mean(0) if ks else None
    for key in sorted({k for v in R.values() for mm in v.values() for k in mm if "|" in k}):
        a = rr("kanc", "desc", key)
        if a is None:
            continue
        base = {n: rr(*x, key) for n, x in {"OnT released": ("ont0", "desc"), "OnT TBox": ("ont", "desc"), "rewrite": ("bx", "name")}.items()}
        bn = max(base, key=lambda n: base[n].mean())
        vb, vk = _boot(a - base[bn]), _boot(a - rr("kont", "desc", key))
        if key != "T3|seen":   # stated in training for this model: not a test
            wins, ties, losses = wins + (vb[1] > 0), ties + (vb[1] <= 0 <= vb[2]), losses + (vb[2] < 0)
        t, st = key.split("|")
        rows.append([f"{ds} · {LAB[t]} · {st.replace('_', ' ')}" + (" *" if key == "T3|seen" else ""), f"{base[bn].mean():.3f} ({bn})", f"{rr('kont', 'desc', key).mean():.3f}",
                     f"{a.mean():.3f}", _fmt(vb), _fmt(vk)])
head = rows[0]
for part, (lo, hi) in enumerate(((1, 11), (11, len(rows)))):
    s = slide(f"Final recipe: K-Ont + ancestor rows ({part + 1}/2)",
              f"Vs the strongest baseline per query set: {wins} significant wins, {ties} ties, {losses} losses of {wins + ties + losses} test sets (* rows excluded)." if part == 0 else
              "MUTAG and battery have no ancestors beyond the direct type: the model equals K-Ont there.")
    table(s, 0.4, 1.6, 12.5, [head] + rows[lo:hi], [3.3, 2.2, 1.0, 1.6, 2.2, 2.2], 11)
    text(s, 0.6, 6.55, 12.1, 0.4, "* seen-individual inference classes are stated in training for this model (not inference); unseen rows are the test.", 11, False, MUTED)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print(OUT, len(prs.slides), "slides")
