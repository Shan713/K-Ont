"""Journal-style figures (double column, 180 mm) for K-Ont.

    .venv-crystallm/Scripts/python.exe docs/diagrams/make_paper_figures.py
Writes docs/diagrams/paper/Fig_KOnt_architecture.{pdf,svg,png} and Fig_KOnt_template_generation.{pdf,svg,png}.
All coordinates are millimetres; text sizes are points at print size. Numbers from docs/BUILD_LOG.md.
"""
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Arc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper")
os.makedirs(OUT, exist_ok=True)
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "abox"))

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "svg.fonttype": "none", "pdf.fonttype": 42})
INK, MUT, LINE = "#1A1A1A", "#5F6368", "#4D4D4D"
ONT, ONT_F = "#2F5D8C", "#E8EEF5"         # OnT (unchanged)
KO, KO_F = "#C2501F", "#FBEAE2"           # added in K-Ont
GRY_F = "#F2F2F2"
CAT, ANO, FAM = "#B2182B", "#2166AC", "#6A3D9A"


def chem(s):
    """'Li3Al3V2O10' -> mathtext with subscripts"""
    return re.sub(r"(\d+)", r"$_{\1}$", s)


class Fig:
    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w / 25.4, h / 25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.W, self.H = w, h

    def box(self, x, y, w, h, fc="white", ec=LINE, lw=0.6, r=1.2, ls="-", z=1):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def t(self, x, y, s, size=6.5, ha="center", va="center", color=INK, weight="normal", style="normal", z=5, **kw):
        self.ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, fontweight=weight, fontstyle=style, zorder=z, **kw)

    def arrow(self, p, q, color=LINE, lw=0.7, rad=0.0, ls="-", head=5, z=3):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw, ls=ls,
                                          connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))

    def line(self, xs, ys, color=LINE, lw=0.6, ls="-", z=2):
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")

    def label(self, x, y, s):
        self.t(x, y, s, size=9, ha="left", va="top", weight="bold")

    def title(self, x, y, s):
        self.t(x, y, s, size=7, ha="left", va="top", weight="bold", color=INK)

    def save(self, name):
        for ext in ("pdf", "svg", "png"):
            self.fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600 if ext == "png" else None, facecolor="white")
        plt.close(self.fig)
        print("wrote", os.path.join(OUT, name + ".{pdf,svg,png}"))


def poincare(F, cx, cy, R, rings=(0.45, 0.75), dots=True):
    F.ax.add_patch(Circle((cx, cy), R, fc="#FAFBFC", ec=LINE, lw=0.7, zorder=1))
    for r in rings:
        F.ax.add_patch(Circle((cx, cy), R * r, fc="none", ec="#C9CDD2", lw=0.4, ls=(0, (2, 2)), zorder=1))


def polar(cx, cy, R, r, a):
    return cx + R * r * math.cos(math.radians(a)), cy + R * r * math.sin(math.radians(a))


# =====================================================================================================================
def fig_architecture():
    F = Fig(180, 104)
    # ---------------- (a) knowledge sources and verbalisation
    F.label(1, 103, "a")
    F.title(6, 102.6, "Ontology + knowledge graph")
    # TBox tree
    F.box(4, 72, 50, 27, fc="white", ec="#C9CDD2", lw=0.5)
    F.t(6, 96.8, "TBox (classes, axioms)", 6, ha="left", color=ONT, weight="bold")
    nodes = {"sf": (16, 91, "structure family"), "ox": (10, 84, "oxide"), "pa": (24, 84, "polyanion"),
             "sp": (6.5, 77, "spinel"), "la": (15, 77, "layered"), "ol": (24, 77, "olivine"),
             "br": (42, 91, "battery role"), "pe": (36, 84, "cathode"), "ne": (48, 84, "anode")}
    for a, b in (("sf", "ox"), ("sf", "pa"), ("ox", "sp"), ("ox", "la"), ("pa", "ol"), ("br", "pe"), ("br", "ne")):
        F.line([nodes[a][0], nodes[b][0]], [nodes[a][1] - 1, nodes[b][1] + 1], color="#9AA0A6", lw=0.5)
    for k, (x, y, s) in nodes.items():
        F.ax.add_patch(Circle((x, y), 0.9, fc=ONT, ec="white", lw=0.3, zorder=4))
        F.t(x, y - 2.3, s, 4.8, color=MUT, bbox=dict(fc="white", ec="none", pad=0.15))
    # ABox graph
    F.box(4, 50, 50, 19.5, fc="white", ec="#C9CDD2", lw=0.5)
    F.t(6, 67.3, "ABox (5,000 materials)", 6, ha="left", color=KO, weight="bold")
    ab = [(11, 58, chem("LiFePO4"), KO), (29, 58, "crystal", KO), (47, 58, "olivine", ONT), (29, 53, "cathode", ONT)]
    for x, y, s, c in ab:
        F.ax.add_patch(Circle((x, y + 2.6), 0.9, fc=c, ec="white", lw=0.3, zorder=4))
        F.t(x, y, s, 5)
    F.arrow((12.2, 60.6), (27.8, 60.6), color=KO, lw=0.5, head=4)
    F.arrow((30.2, 60.6), (45.8, 60.6), color=KO, lw=0.5, head=4)
    F.arrow((11.8, 59.9), (27.9, 55.9), color=KO, lw=0.5, head=4)
    F.t(20, 62.3, "has structure", 4.6, color=KO, style="italic")
    F.t(38, 62.3, "has family", 4.6, color=KO, style="italic")
    F.t(18, 55.3, "role", 4.6, color=KO, style="italic")
    # verbalised rows
    F.title(6, 46.5, "Verbalised training rows")
    rows = [(r"$C \sqsubseteq D$", "spinel structure  ⊑  oxide structure family", ONT),
            (r"$x \sqsubseteq C$", "“Material: LiFePO$_4$ · Pnma …”  ⊑  substance", KO),
            (r"$x \sqsubseteq \exists r.y$", "“Material …”  ⊑  ∃ has structure . “Crystal …”", KO)]
    for i, (lhs, rhs, c) in enumerate(rows):
        y = 40.5 - i * 6.2
        F.box(4, y - 2.5, 50, 5, fc=ONT_F if c == ONT else KO_F, ec=c, lw=0.5, r=0.8)
        F.t(6, y, lhs, 6, ha="left", color=c)
        F.t(18, y, rhs.replace("⊑", r"$\sqsubseteq$").replace("∃", r"$\exists$"), 4.8, ha="left")
    F.t(4, 19.5, "73,317 type rows · 6,043 relation rows\n3,982 materials trained · 1,018 held out", 5, ha="left", va="top", color=MUT, linespacing=1.4)

    # ---------------- (b) shared encoder
    F.label(58, 103, "b")
    F.title(63, 102.6, "Shared text encoder")
    # token strip
    for i in range(9):
        F.ax.add_patch(Rectangle((63 + i * 2.6, 88.5), 2.2, 3.2, fc="#DADCE0" if i % 3 else "#BDC1C6", ec="none", zorder=2))
    F.t(75, 94, "tokens (≤ 256)", 5, color=MUT)
    F.arrow((75, 88), (75, 84.5))
    F.ax.add_patch(Polygon([(63, 84), (87, 84), (82, 70), (68, 70)], closed=True, fc=ONT_F, ec=ONT, lw=0.7, zorder=2))
    F.t(75, 79.5, "MiniLM-L12", 6.5, weight="bold", color=ONT)
    F.t(75, 75.2, "12 layers · d = 384", 5, color=MUT)
    F.arrow((75, 70), (75, 66.5))
    F.t(78.5, 68.2, "mean pool", 4.8, ha="left", color=MUT)
    for i in range(8):
        F.ax.add_patch(Rectangle((71.4 + i * 0.95, 61.5), 0.85, 4.5, fc=ONT, alpha=0.25 + 0.09 * (i % 5), ec="none", zorder=2))
    F.t(75, 58.8, r"$\mathbf{x} \in \mathbb{R}^{384}$", 6.5)
    F.arrow((80, 63.7), (116.5, 72), rad=-0.15)
    F.t(95, 61.5, r"read as a point in $\mathbb{B}^{384}_{c}$", 5.2, color=MUT)
    # relation branch
    F.box(60, 38, 30, 9, fc=GRY_F, ec="#9AA0A6", lw=0.5)
    F.t(75, 44.2, "relation name", 5, color=MUT)
    F.t(75, 40.6, "“has structure”", 5.5, style="italic")
    F.arrow((75, 47.2), (75, 55.8), ls=(0, (2, 1.5)), color="#9AA0A6")
    F.t(76.5, 51.5, "same\nencoder", 4.6, ha="left", color=MUT, linespacing=1.1)
    F.arrow((75, 37.8), (75, 33.5))
    F.box(64, 26.5, 22, 7, fc=ONT_F, ec=ONT, lw=0.6)
    F.t(75, 30, r"Linear 384 → 193", 5.5, color=ONT)
    F.arrow((75, 26.3), (75, 22.5))
    F.t(75, 19.5, r"$\theta = \pi\,\tanh(\cdot) \in \mathbb{R}^{192}$", 6)
    F.arrow((86, 20), (127, 40), rad=0.18)
    F.t(98.5, 18.3, r"rotation $R_{\theta}$", 5.2, color=MUT)

    # ---------------- (c) Poincaré ball
    F.label(110, 103, "c")
    F.title(115, 102.6, r"Hyperbolic space  $\mathbb{B}^{384}_c$,  $c = 1/384$")
    cx, cy, R = 145, 63, 30
    poincare(F, cx, cy, R)
    F.ax.add_patch(Circle((cx, cy), 0.9, fc=INK, zorder=4))
    F.t(cx + 1.8, cy - 2.2, "root", 4.8, color=MUT, ha="left")
    fams = [(30, CAT, "cathodes"), (150, ANO, "anodes"), (265, FAM, "crystals")]
    rng = np.random.default_rng(3)
    for a, c, name in fams:
        px, py = polar(cx, cy, R, 0.42, a)
        F.line([cx, px], [cy, py], color="#9AA0A6", lw=0.5)
        F.ax.add_patch(Circle((px, py), 1.0, fc=c, ec="white", lw=0.3, zorder=4))
        for da in (-14, 0, 14):
            qx, qy = polar(cx, cy, R, 0.7, a + da)
            F.line([px, qx], [py, qy], color="#C1C5CA", lw=0.4)
            F.ax.add_patch(Circle((qx, qy), 0.7, fc=c, ec="white", lw=0.25, zorder=4, alpha=0.85))
            for k in range(5):
                rx, ry = polar(cx, cy, R, 0.9 + rng.uniform(-0.03, 0.04), a + da + rng.uniform(-6, 6))
                F.ax.add_patch(Circle((rx, ry), 0.42, fc=c, ec="none", zorder=3, alpha=0.6))
        lx, ly = polar(cx, cy, R, 1.13, a)
        F.t(lx, ly, name, 5.2, color=c, weight="bold")
    # depth arrow and geodesic distance
    xx, xy = polar(cx, cy, R, 0.88, -14)
    F.arrow((cx, cy), (xx, xy), color=INK, lw=0.6, head=4)
    F.ax.add_patch(Circle((xx, xy), 0.75, fc=INK, ec="white", lw=0.3, zorder=5))
    F.t(xx + 1.6, xy - 1.6, r"$x$", 6, ha="left")
    F.t(*polar(cx, cy, R, 0.5, -24), r"$\Vert x \Vert$", 5.8)
    p2 = polar(cx, cy, R, 0.42, 30)
    F.ax.add_patch(FancyArrowPatch(p2, (xx, xy), arrowstyle="-", color=KO, lw=0.8, connectionstyle="arc3,rad=-0.3", zorder=3))
    F.t(*polar(cx, cy, R, 0.83, 9), r"$d(x, C)$", 5.8, color=KO, ha="left")
    F.t(p2[0] - 1.4, p2[1] + 2.0, r"$C$", 6, color=KO)
    # rotation
    ya, yb = polar(cx, cy, R, 0.7, 251), polar(cx, cy, R, 0.7, 279)
    F.ax.add_patch(FancyArrowPatch(ya, yb, arrowstyle="-|>", mutation_scale=4, color=KO, lw=0.7, connectionstyle="arc3,rad=0.35", zorder=5))
    F.t(cx, cy - R * 0.5, r"$R_\theta(y)$", 5.5, color=KO)
    F.t(cx, cy - R - 7.6, "general → centre · individuals → rim", 5, color=MUT)

    # ---------------- (d) objective and (e) scoring
    F.ax.plot([58, 178], [14.5, 14.5], color="#D5D8DC", lw=0.5)
    F.label(58, 13.5, "d")
    F.title(63, 13.1, "Training objective")
    F.t(63, 8.4, r"$\mathcal{L}_{cl}=[d(x,p)-d(x,n)+5]_+$    $\mathcal{L}_{ce}=[\Vert p\Vert-\Vert x\Vert+0.5]_+$    $\mathcal{L}_{ex}=d(x,R_\theta(y))$", 5.6, ha="left")
    F.t(63, 3.6, r"$\mathcal{L}_{ib}=[d(x,R_\theta(y_i))-d(x,R_\theta(y_j))+5]_+$", 5.6, ha="left", color=KO)
    F.t(104.5, 3.6, "in-batch negatives", 4.8, ha="left", color=KO, style="italic")
    F.label(128, 13.5, "e")
    F.title(133, 13.1, "Scoring")
    F.t(133, 8.4, r"$s(x \sqsubseteq C) = -\,[\,d(x,C) + \lambda(\Vert C\Vert - \Vert x\Vert)\,]$", 5.6, ha="left")
    F.t(133, 3.6, r"typing · relations · retrieval $\cos(q,c)$", 5.6, ha="left", color=MUT)
    # legend
    F.box(4, 2.5, 4, 2.6, fc=ONT_F, ec=ONT, lw=0.5, r=0.4)
    F.t(9.5, 3.8, "OnT (unchanged)", 5, ha="left")
    F.box(30, 2.5, 4, 2.6, fc=KO_F, ec=KO, lw=0.5, r=0.4)
    F.t(35.5, 3.8, "added in K-Ont", 5, ha="left")
    F.save("Fig_KOnt_architecture")


# =====================================================================================================================
def crystal(F, path, x, y, w, rep=(1, 1, 1), rot="10x,-20y,0z", host=None):
    """draw a CIF as vector circles inside [x, x+w] x [y, y+w]"""
    from ase.visualize.plot import plot_atoms
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    s = host if host is not None else Structure.from_file(path)
    col = {"Li": "#7FBF7F", "O": "#E04040", "Ti": "#9AA0AA", "V": "#6A5ACD", "Al": "#F0A030", "Mn": "#8E44AD", "Ni": "#3A7BD5", "Fe": "#B8651B"}
    a = AseAtomsAdaptor.get_atoms(s).repeat(rep)
    sub = F.fig.add_axes([x / F.W, y / F.H, w / F.W, w / F.H])
    plot_atoms(a, sub, rotation=rot, colors=[col.get(e, "#888888") for e in a.get_chemical_symbols()],
               radii=[0.45 if e == "O" else 0.6 for e in a.get_chemical_symbols()], show_unit_cell=2)
    for p in sub.patches:
        p.set_linewidth(0.15)
    for l in sub.lines:
        l.set_linewidth(0.3)
    sub.axis("off")


def fig_template():
    import random
    import gen30k_templates as gt
    import gen30k_mixed as gm
    import phaseC_generate as gen
    from pymatgen.core import Structure
    F = Fig(180, 92)
    rows = gt.pool_rows()
    tpl = gen.reference_from_text(rows["mp-752510"]["cif"])
    new = Structure.from_file(os.path.join(REPO, "data/gen30k/release/Li-Al-V-O/G025-Li-Al-V-O-0115.cif"))
    host = gen.reference_from_text(rows["mp-1045540"]["cif"]).get_primitive_structure()
    mixed = gm.order(host, {"Al": 3, "Mn": 1}, 4, random.Random(0), starts=16)[0][1]

    # ---------------- (a) formulas
    F.label(1, 91, "a")
    F.title(6, 90.6, "Composition")
    F.box(3, 66, 27, 19, fc=GRY_F, ec="#9AA0A6", lw=0.5)
    F.t(16.5, 80.6, "Li–Al–V–O", 7, weight="bold")
    F.t(16.5, 75.6, r"$\sum n_i q_i = 2\,n_{\mathrm{O}}$", 6)
    F.t(16.5, 70.4, "charge-balanced\nformulas", 5, color=MUT, linespacing=1.15)
    F.arrow((16.5, 65.6), (16.5, 59.6))
    F.box(4, 51.5, 25, 8, fc="white", ec=INK, lw=0.6)
    F.t(16.5, 55.5, chem("Li3Al3V2O10"), 7)
    F.t(16.5, 47.2, "4,463 formulas\n31 Li-oxide systems", 5, color=MUT, va="top", linespacing=1.3)

    # ---------------- (b) K-Ont retrieval
    F.label(33, 91, "b")
    F.title(38, 90.6, "K-Ont framework retrieval")
    cx, cy, R = 52, 70, 13.5
    poincare(F, cx, cy, R, rings=(0.5,))
    rng = np.random.default_rng(7)
    pts = []
    for k in range(26):
        a, r = rng.uniform(0, 360), rng.uniform(0.55, 0.95)
        pts.append(polar(cx, cy, R, r, a))
    for p in pts:
        F.ax.add_patch(Circle(p, 0.45, fc="#9AA0A6", ec="none", zorder=3))
    q = polar(cx, cy, R, 0.78, 40)
    top = [polar(cx, cy, R, 0.86, 30), polar(cx, cy, R, 0.72, 55), polar(cx, cy, R, 0.92, 48)]
    for p in top:
        F.line([q[0], p[0]], [q[1], p[1]], color=KO, lw=0.5)
        F.ax.add_patch(Circle(p, 0.65, fc=ONT, ec="white", lw=0.3, zorder=4))
    F.ax.plot(*q, marker="*", ms=6, color=KO, zorder=5, mec="white", mew=0.3)
    F.t(cx, cy - R - 2.5, "query = composition only", 5, color=MUT)
    lst = [("1", chem("Li3Ti2V3O10"), "0.91"), ("2", chem("Li3V3Cr2O10"), "0.84"), ("3", chem("Li3Ti2Mn3O10"), "0.78")]
    for i, (r_, f, s) in enumerate(lst):
        y = 49.5 - i * 4.4
        F.t(38.5, y, r_, 5.5, color=ONT, weight="bold")
        F.t(41.5, y, f, 5.8, ha="left")
        F.t(66, y, s, 5.5, ha="right", color=MUT)
    F.t(52, 36.4, r"score $=\cos(q, c)$", 5.3, color=MUT)
    F.arrow((29.3, 55.5), (37.8, 66), rad=-0.2)

    # ---------------- (c) builders
    F.label(70, 91, "c")
    F.title(75, 90.6, "Structure building")
    F.box(72, 50.5, 72, 36.8, fc="white", ec="#C9CDD2", lw=0.5, r=1)
    F.t(74.5, 86, "one-to-one substitution", 5.6, ha="left", color=INK, weight="bold")
    crystal(F, None, 73, 55, 22, rep=(2, 1, 1), host=tpl)
    crystal(F, None, 119.5, 55, 22, rep=(2, 1, 1), host=new)
    F.arrow((96.5, 66), (118, 66))
    F.t(107.3, 71.5, r"Ti → V,  V → Al", 5.3)
    F.t(107.3, 61.8, r"$V' = V\,\frac{\sum r'^3}{\sum r^3}$", 5.5)
    F.t(84, 53.3, "known template", 4.8, color=MUT)
    F.t(130.5, 53.3, "new structure", 4.8, color=MUT)
    F.box(72, 9.5, 72, 38, fc="white", ec="#C9CDD2", lw=0.5, r=1)
    F.t(74.5, 45, "host-based (mixed-site)", 5.6, ha="left", color=INK, weight="bold")
    crystal(F, None, 73, 14, 22, rep=(2, 2, 1), host=host)
    crystal(F, None, 119.5, 14, 22, rep=(2, 2, 1), host=mixed)
    F.arrow((96.5, 25), (118, 25))
    F.t(107.3, 30.8, "supercell + ordering", 5.3)
    F.t(107.3, 21.2, r"$\min_{\sigma}\ q_\sigma^{\top} F\, q_\sigma$", 5.8)
    F.t(84, 12.3, "single-metal host", 4.8, color=MUT)
    F.t(130.5, 12.3, "metals on host sites", 4.8, color=MUT)
    F.arrow((66.5, 52), (72, 68), rad=-0.15)
    F.arrow((66.5, 40), (72, 30), rad=0.15)
    F.t(150, 4.2, "Li", 5, color="#3C8C3C", weight="bold")
    F.t(155, 4.2, "O", 5, color="#C03030", weight="bold")
    F.t(159.5, 4.2, "Ti", 5, color="#707680", weight="bold")
    F.t(164, 4.2, "V", 5, color="#5A4ABD", weight="bold")
    F.t(168.5, 4.2, "Al", 5, color="#D08A20", weight="bold")
    F.t(173.5, 4.2, "Mn", 5, color="#7E349D", weight="bold")

    # ---------------- (d) bond filter + CHGNet selection
    F.label(146, 91, "d")
    F.title(151, 90.6, "Filter and select")
    F.box(148, 74, 30, 13.5, fc="white", ec="#C9CDD2", lw=0.5)
    F.t(163, 84.6, "bond-length floors", 5.4, weight="bold")
    F.t(163, 80.2, r"$d_{\min} \geq d_{\mathrm{floor}}$", 6)
    F.t(163, 76.3, "451 real oxides · ≤ 10% strain", 4.6, color=MUT)
    F.line([144.2, 146], [69.5, 69.5])
    F.line([144.2, 146, 146], [28.5, 28.5, 77])
    F.arrow((146, 77), (148, 77))
    F.arrow((163, 73.6), (163, 68.8))
    # CHGNet energy bars
    F.box(148, 36, 30, 32.5, fc="white", ec="#C9CDD2", lw=0.5)
    F.t(163, 65.6, "CHGNet", 5.6, weight="bold")
    e0 = [0.62, 0.45, 0.88, 0.35, 0.74, 0.55]
    order = np.argsort(e0)
    for i, v in enumerate(e0):
        x = 151 + i * 4.2
        top3 = i in order[:3]
        F.ax.add_patch(Rectangle((x, 44), 2.8, 15 * v, fc=ONT if top3 else "#C9CDD2", ec="none", zorder=2))
    best = order[0]
    F.ax.plot(151 + best * 4.2 + 1.4, 44 + 15 * e0[best] + 2.2, marker="v", ms=3.5, color=KO, zorder=4)
    F.line([150, 176], [44, 44], color=LINE, lw=0.5)
    F.t(163, 41.2, r"single point $e_0$ → relax top 3", 4.6, color=MUT)
    F.t(163, 38, r"pick $\arg\min\, e_1$", 4.8, color=KO)
    F.arrow((163, 35.6), (163, 31))
    F.box(148, 18, 30, 13, fc="white", ec=INK, lw=0.7)
    F.t(163, 27.4, "ranked structures", 5.5, weight="bold")
    F.t(163, 23.3, r"$E_{\mathrm{hull}} \leq 0.1$ eV atom$^{-1}$", 5.2)
    F.t(163, 20, "+ provenance", 4.8, color=MUT)

    # ---------------- (e) result inset
    F.label(1, 33, "e")
    sub = F.fig.add_axes([6 / 180, 7.5 / 92, 56 / 180, 22 / 92])
    lab = ["random", "K-Ont", "K-Ont +\nCHGNet", "pool\nceiling"]
    val = [43.2, 51.7, 68.0, 69.5]
    sub.bar(range(4), val, color=["#C9CDD2", ONT, KO, "white"], edgecolor=["#C9CDD2", ONT, KO, LINE], linewidth=0.6, width=0.62)
    for i, v in enumerate(val):
        sub.text(i, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=5)
    sub.set_xticks(range(4), lab, fontsize=4.8)
    sub.set_ylim(0, 85)
    sub.set_yticks([0, 40, 80])
    sub.tick_params(labelsize=4.8, length=1.5, width=0.4, pad=1)
    sub.set_ylabel("stable (%)", fontsize=5, labelpad=1)
    for sp in ("top", "right"):
        sub.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        sub.spines[sp].set_linewidth(0.4)
    sub.set_title("400 new formulas, CHGNet", fontsize=5, pad=2, color=MUT)
    F.save("Fig_KOnt_template_generation")


if __name__ == "__main__":
    fig_architecture()
    fig_template()
