"""K-Ont architecture diagrams for external review: internal architecture and template generation.

    .venv-crystallm/Scripts/python.exe docs/diagrams/make_architecture.py
Writes, next to this file:
    G025_KOnt_Internal_Architecture.{drawio,svg,png}
    G025_KOnt_Template_Generation_Detailed.{drawio,svg,png}
Every number is from docs/BUILD_LOG.md (step numbers in docs/KONT_CONTEXT.md).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagram_lib import Diagram  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def legend(D, items, x0, y0=22, w=205):
    for i, (label, kind) in enumerate(items):
        D.box(x0 + i * (w + 8), y0, w, 30, label, [], kind, tsize=11, align="center")


# =====================================================================================================================
def internal():
    D = Diagram(2600, 1910, "K-Ont internal architecture",
                "Ontology Transformer (OnT) extended from ontology classes to knowledge-graph individuals: training data, encoder, hyperbolic geometry, objective, scoring and evaluation")
    legend(D, [("OnT component (unchanged)", "ont"), ("Added in K-Ont", "kont"), ("Data / input", "data"), ("Evaluation", "eval"), ("Example (real data)", "code")], 1520, w=200)
    P = D.P

    # ---------------- lane 1: knowledge sources
    D.lane(30, 100, 330, 1300, "1 · Knowledge sources")
    ont = D.box(48, 140, 294, 250, "battGPT ontology (TBox)", [
        "OWL 2 DL; extends EMMO and BattINFO", "• 32 classes · 28 object · 30 data properties",
        "• StructureFamily: 9 disjoint leaves (layered oxide, spinel, rock salt, olivine, NASICON, garnet, perovskite, LGPS-type, argyrodite)",
        "• Battery roles: positive / negative electrode, electrolyte, separator", "• Consistency checked with ELK and HermiT",
        "~tbox/build_schema.py → data/battgpt_tbox.owl"], "data")
    D.box(48, 408, 294, 305, "battGPT population pipeline", [
        "#1 Select", "MP materials with Li/Na, ≤ 0.15 eV/atom above hull, ≤ 40 atoms, 2–5 elements", "#2 Fetch",
        "structure, band gap, formation energy, elastic and electrode data (mp-api)", "#3 Analyse",
        "space group, CrystalNN bonds, bond-valence oxidation states, SMACT (pymatgen)", "#4 Label",
        "family: atom ratio + space group · role: composition rule", "#5 Build · 6 Validate", "RDF triples with QUDT units and provenance (rdflib)"], "data")
    kg = D.box(48, 731, 294, 165, "Knowledge graph (ABox)", [
        "• 5,000 materials · 5,000 crystals · 85 elements", "• 5.6 M triples; LiFePO₄ alone = 176 nodes",
        "• 527 polymorph groups (same formula, different crystal)", "~battGPT/output/battgpt_kg_grow_5000_v2"], "data")
    D.edge([P(D.items[-2], "b"), P(kg, "t")])
    D.box(48, 914, 294, 190, "OnT-MiniLM-L12-galen", [
        "Published OnT model (Yang et al., ISWC 2025) trained on GALEN, 35,501 medical concepts",
        "• start weights of K-Ont (lane 3)", "• untrained baseline in every evaluation (lane 6)", "~Hugging Face: Hui97/OnT-MiniLM-L12-galen"], "ont")
    ret = D.box(48, 1122, 294, 260, "Retention sets", [
        "Used only by the retrieval fine-tune (lane 5). Their embeddings under the trained K-Ont are frozen as teacher targets:",
        "• all knowledge-graph sentences (materials, crystals, elements)", "• 20,000 GALEN concept names",
        "• 23 relation and label phrases", "~keeps typing, families, roles and GALEN while retrieval is learned (recipe 52c, 3 seeds)"], "data")

    # ---------------- lane 2: training-data construction
    D.lane(380, 100, 720, 1300, "2 · Training-data construction")
    D.text(398, 136, 684, "TBox path — OnT's own preparation (unchanged)", 11.5, "bold", "#1E3F70")
    t1 = D.box(398, 158, 330, 150, "DeepOnto verbaliser", [
        "tbox/prepare.py → OnT prepare_ontology_data (Java + DeepOnto)", "• class IRI → label: “spinel structure”",
        "• axioms normalised to nf1–nf4", "• forms: C ⊑ D, C ⊑ ∃r.D, C ⊓ D ⊑ E"], "ont")
    t2 = D.box(752, 158, 330, 150, "TBox training files", [
        "`train.jsonl        C ⊑ D + 10 negatives", "`train_exist.jsonl  C ⊑ ∃r.D", "`val.json, concept_names.json,", "`role_names.json", "~data/battgpt_ont/"], "ont")
    D.edge([P(ont, "r", 0.38), (368, P(ont, "r", 0.38)[1]), (368, 233), P(t1, "l")])
    D.edge([P(t1, "r"), P(t2, "l")])
    D.text(398, 326, 684, "ABox path — K-Ont (new)", 11.5, "bold", "#1F5A38")
    a1 = D.box(398, 348, 330, 172, "Extract · abox/extract.py", [
        "rdflib walk: material → crystal → unit cell → sites → species → element", "• one record per material → entities.json",
        "• physically impossible values dropped (e.g. bulk modulus −4,729.5 GPa)"], "kont", badge=1)
    a2 = D.box(752, 348, 330, 172, "Verbalise · abox/verbalize.py", [
        "one “Label: value” line per fact, fixed rounding", "• variants: full / no-geometry; ≤ 256 tokens (longest 245)",
        "• --no-labels: family and role lines removed", "• crystal sentence has no formula or name (leak fix)"], "kont", badge=2)
    a2b = D.box(398, 538, 330, 145, "Number channel · abox/numeric.py", [
        "19 standardised numbers per material (full variant)", "• separate list, not used in training",
        "• properties missing for > 50% left out, not zero-filled"], "kont")
    a3 = D.box(752, 538, 330, 145, "Split · abox/split.py", [
        "80 / 20 by material; each polymorph group kept on one side", "• 3,982 trained · 1,018 held out (in no row)",
        "• 109 of 527 polymorph groups held out"], "kont", badge=3)
    D.edge([P(kg, "r"), (372, P(kg, "r")[1]), (372, 434), P(a1, "l")])
    D.edge([P(a1, "r"), P(a2, "l")])
    D.edge([P(a1, "b"), P(a2b, "t")])
    D.edge([P(a2, "b"), P(a3, "t")])
    a4 = D.box(398, 701, 684, 232, "Training rows · abox/rows.py", [
        "#Type rows: child ⊑ parent, one negative", "• material ⊑ substance   (negatives: crystal structure, chemical element, …)",
        "• crystal ⊑ crystal structure   (negatives: the 4 structure-family tier classes)", "• element ⊑ chemical element   · 13 family / role individuals ⊑ their class (×20)",
        "#Relation rows: x ⊑ ∃r.D", "• material ⊑ ∃has structure.crystal", "• material ⊑ ∃belongs to electrode.role individual",
        "• crystal ⊑ ∃has structure family.family individual"], "kont", badge=4)
    D.edge([P(a3, "b"), (917, 701)])
    a5 = D.box(398, 951, 684, 140, "Merge · merge_datasets.py", [
        "TBox rows repeated to a fixed share: 15% of type rows, 5% of relation rows (else 62k ABox rows drown 16 axioms)",
        "• self-negatives and identical-text negatives dropped", "#73,317 type rows (62,355 ABox + 10,962 TBox) · 6,043 relation rows (5,740 + 303)",
        "~data/battgpt_merged_grow_5000_v2_full/"], "kont", badge=5)
    D.edge([P(a4, "b"), P(a5, "t")])
    D.edge([P(t2, "r"), (1092, 233), (1092, 1000), (1082, 1000)], "TBox rows")
    D.box(398, 1109, 684, 272, "Example rows (real, shortened)", [
        '`type      {"child": "Material: LiC6 (mp-1001581)', '`                     Type: substance · Formula: LiC6',
        '`                     Band gap: 0.00 eV · Formation energy: -0.035 eV/atom', '`                     Space group: P6/mmm (#191) · Sites: 7 (Li:1, C:6)",',
        '`           "parent": "substance",  "negative": ["crystal structure"]}', "",
        '`relation  {"Concept": "Material: LiC6 (mp-1001581) ...",', '`           "role": "has structure",',
        '`           "con": "Type: crystal structure · Space group: P6/mmm (#191)', '`                   Lattice: a=3.6495 ... · Sites: 7 (Li:1, C:6)"}'], "code")

    # ---------------- lane 3: encoder
    D.lane(1120, 100, 640, 1300, "3 · Encoder — OnT model class, one set of weights")
    e1 = D.box(1138, 140, 604, 62, "Tokeniser", ["WordPiece; at most 256 tokens (ONT_MAX_SEQ; 512 for long sentences)"], "ont")
    e2 = D.box(1138, 220, 604, 112, "MiniLM-L12 transformer (all-MiniLM-L12-v2)", [
        "• 12 layers · 12 attention heads · hidden size 384 · ≈ 33 M parameters", "• initialised from OnT-MiniLM-L12-galen (lane 1)",
        "• gradient checkpointing so training fits an 8 GB GPU (our patch)"], "ont")
    e3 = D.box(1138, 350, 604, 62, "Mean pooling", ["token vectors averaged over the attention mask  →  x ∈ ℝ³⁸⁴"], "ont")
    e4 = D.box(1138, 430, 604, 165, "Poincaré ball 𝔹ᶜ (geoopt)", [
        "x is read directly as a point in the ball; there is no projection layer", "• curvature c = 1/384 = 0.0026; radius 1/√c = 19.6",
        "`d(x, y) = (2/√c) · artanh( √c · ‖ −x ⊕ y ‖ )        Möbius addition ⊕", "`‖x‖ := d(0, x)    depth: general concepts near the centre, individuals near the rim"], "ont")
    e5 = D.box(1138, 613, 604, 125, "Relation encoder (role_model)", [
        "relation name, e.g. “has structure family” → encoder → Linear(384 → 193)", "`θ = π · tanh(z[1:]) ∈ ℝ¹⁹²        z[0] = scale (computed, unused)",
        "• a new relation needs no new parameters: its rotation comes from its name"], "ont")
    e6 = D.box(1138, 756, 604, 125, "Rotation: the point for ∃r.C", [
        "split C into halves a, b ∈ ℝ¹⁹² (192 planes)", "`rot_r(C) = [ a·cos θ − b·sin θ ;  a·sin θ + b·cos θ ]",
        "• “x has relation r to C”  ⇔  x lies close to rot_r(C)"], "ont")
    for a, b in ((e1, e2), (e2, e3), (e3, e4), (e5, e6)):
        D.edge([P(a, "b"), P(b, "t")])
    D.edge([P(e4, "l", 0.7), (1130, P(e4, "l", 0.7)[1]), (1130, 840), P(e6, "l", 0.67)], label="C", label_at=(1130, 780))
    D.box(1138, 899, 604, 132, "Training run (K-Ont v2) · train_ont.py", [
        "• batch 32 · 3 epochs · 6,876 steps · 2 h 20 min (1.15 s per step)", "• peak GPU memory 1.23 GB on an RTX 4060 laptop GPU",
        "• flags: --in-batch-negs, gradient checkpointing; start from OnT-MiniLM-L12-galen", "~output: data/runs/full_grow5000_v2/final"], "kont")
    D.box(1138, 1049, 604, 160, "Our patches to OnT (patches/*.patch, re-applied after a fresh clone)", [
        "• ont_exist_inbatch_negatives — relation negatives from other rows (lane 4)",
        "• ont_gpu_training_fixes — gradient checkpointing, last-epoch model, NumPy 2.4", "• ont_pipeline_device_fix — one device for model and trainer",
        "• ont_max_seq_env — longer sentences; ont_exist_hard_negatives — tested (Step 51), not used"], "kont")
    D.box(1138, 1227, 604, 155, "What K-Ont does not change", [
        "Same model class, same parameter count, same scoring function as OnT.", "Every difference comes from three places:",
        "• the training data (individuals and their relation facts)", "• the relation negatives in the loss",
        "• the retrieval fine-tune with retention (lane 5)"], "ont")
    D.edge([P(a5, "r", 0.75), (1110, P(a5, "r", 0.75)[1]), (1110, 171), P(e1, "l")], "training rows", label_at=(1110, 600))

    # ---------------- lane 4: objective
    D.lane(1780, 100, 790, 560, "4 · Training objective")
    o1 = D.box(1798, 140, 368, 130, "Clustering loss (OnT)", [
        "`L_cl = max(0, d(x,p) − d(x,n) + 5.0)", "x child, p true parent, n negative", "• puts the child on its parent's branch"], "ont")
    o2 = D.box(2184, 140, 368, 130, "Centripetal loss (OnT)", [
        "`L_ce = max(0, ‖p‖ − ‖x‖ + 0.5)", "• parent nearer the centre than the child: depth", "• with clustering alone there is no depth"], "ont")
    o3 = D.box(1798, 288, 368, 165, "Existence loss (OnT)", [
        "`L_ex = d(x, rot_r(D)) + centripetal term", "for relation rows x ⊑ ∃r.D",
        "• OnT draws the negatives from the batch's type rows; on our data 96% are class labels, so crystal A is never contrasted with crystal B"], "ont")
    o4 = D.box(2184, 288, 368, 165, "In-batch contrast (K-Ont patch)", [
        "`L_ib = max(0, d(x,rot(D_i)) − d(x,rot(D_j)) + 5)", "j = another row in the batch: same relation, both targets individual sentences, different text",
        "• own-crystal MRR 0.139 → 1.000 (51 unseen)"], "kont")
    D.box(1798, 471, 754, 170, "Total loss per step", [
        "`L = L_cl + L_ce  (type rows)    +    L_ex + L_ib  (relation rows)", "• all weights 1.0; OnT's trainer (sentence-transformers); 3 epochs",
        "• one encoder for class names, individuals and relation names: they share one space",
        "• λ (depth weight of the score, lane 5) is chosen after training on val.json; 0.0 on the 5,000-material run"], "ont")
    D.edge([P(e4, "r", 0.35), (1766, P(e4, "r", 0.35)[1]), (1766, 205), P(o1, "l")], "x, p, n", label_at=(1766, 330))
    D.edge([P(e6, "r", 0.4), (1774, P(e6, "r", 0.4)[1]), (1774, 370), P(o3, "l")], "rot_r(D)", label_at=(1774, 620))

    # ---------------- lane 5: scoring and outputs
    D.lane(1780, 680, 790, 720, "5 · Scoring heads and outputs")
    r1 = D.box(1798, 720, 754, 110, "Subsumption score (OnT, unchanged)", [
        "`s(x ⊑ C) = − [ d(x, C) + λ · ( ‖C‖ − ‖x‖ ) ]", "• relation score: the same function against rot_r(C)",
        "• every output is a ranking of candidates by s; rankings are evaluated with H@k and MRR"], "ont")
    D.edge([P(e6, "r", 0.85), (1788, P(e6, "r", 0.85)[1]), (1788, 775), P(r1, "l")])
    q = [D.box(1798, 848, 368, 120, "Typing", ["query: sentence of a material, crystal or element", "candidates: the 32 class names", "e.g. NaMnPO₄ → substance (−18.67), 1st"], "ont"),
         D.box(2184, 848, 368, 120, "Structure family", ["query: crystal sentence", "candidates: rot(has structure family, 9 families)", "e.g. → olivine −14.02 vs perovskite −16.59"], "kont"),
         D.box(1798, 986, 368, 120, "Battery role", ["query: material sentence", "candidates: rot(belongs to electrode, roles)", "e.g. → cathode −13.59 vs anode −22.93"], "kont"),
         D.box(2184, 986, 368, 120, "Own crystal", ["query: material sentence", "candidates: rot(has structure, 1,018 held-out crystals)", "MRR 0.982 (random 0.007)"], "kont")]
    D.edge([(1982, 830), (1982, 848)])
    D.edge([(2368, 830), (2368, 848)])
    rx = D.box(1798, 1124, 754, 258, "Retrieval extension: “has the framework of”  (abox/kg_retriever_ft.py · abox/kont_framework.py)", [
        "query = composition only (formula, chemical system, site counts) · candidates = known materials with the same anonymous formula (full sentence)",
        "`s(q, c) = e^τ · cos(q, c)                 τ learned, initial e³ = 20",
        "`L_rank = log Σ_all e^s − log Σ_pos e^s    positives: same space group as the target",
        "`L_keep = mean ‖f(t) − f₀(t)‖² / ‖f₀(t)‖²   over the retention sets (lane 1)",
        "• AdamW, lr 2·10⁻⁵, 3 epochs, 4 targets × 12 candidates per step; trained only on K-Ont-seen materials",
        "#Output: the K-Ont retriever → used in K-Ont template generation (separate diagram)"], "kont")
    D.edge([P(ret, "b"), (195, 1410), (2175, 1410), P(rx, "b")], "teacher embeddings", dashed=True, label_at=(1200, 1410))

    # ---------------- lane 6: evaluation
    D.lane(30, 1428, 2540, 292, "6 · Evaluation on 1,018 held-out materials — untrained OnT scored on the same sentences  (abox/phase5_checks.py · abox/hyperbolic_proof.py)", "#8A5A12")
    cells = [("Material typed “substance”", "0%", "100%", ""), ("Crystal typed “crystal structure”", "100%", "99.7%", "already given by the text"),
             ("Ontology axioms, parent ranked first (MRR)", "0.28", "0.97", ""), ("Battery role, label line removed", "67%", "100%", "always “cathode”: 84%"),
             ("Structure family, label line removed", "30%", "98.8%", "largest family: 47%"), ("Own crystal among 1,018 (MRR)", "0.17", "0.98", "random 0.007"),
             ("Child farther from centre than parent", "12 / 16", "16 / 16", "subclass axioms"), ("Rebuild ontology links from distances (MAP)", "0.40", "0.94", "random 0.24")]
    for i, (t, a, b, n) in enumerate(cells):
        D.box(48 + i * 315, 1468, 300, 150, t, ["", f"#OnT (untrained)   {a}", f"#K-Ont   {b}"] + ([f"~{n}"] if n else []), "eval", tsize=13.5, bsize=15, align="center", valign="middle")
    D.box(48, 1634, 2504, 70, "Controls", [
        "No sentence contains a family or role line; pass criteria fixed before the run (Step 36). Without the ontology's axioms, typing falls to 64% and axiom MRR to 0.31 (Step 54). "
        "Family and role labels in the graph are rule-assigned, so ≈100% means the graph's rules were learned from chemistry."], "plain", tsize=13, bsize=12.5)

    # ---------------- lane 7: worked example
    D.lane(30, 1740, 2540, 150, "7 · Worked example — NaMnPO₄ (mp-17967), held out of training  (abox/kont_output_example.py)", "#334155")
    ex = [("Input sentence", ["Material: NaMnPO4 · Mn–Na–O–P · band gap 3.06 eV · Pnma (#62) · Sites: 28 (Na 4, Mn 4, P 4, O 16)"]),
          ("Encoder output", ["x ∈ ℝ³⁸⁴ at depth ‖x‖ = 18.7, near the rim (untrained OnT: 14.4)"]),
          ("Typing", ["substance −18.67, ranked 1st of 32 (untrained OnT: 5th)"]),
          ("Structure family", ["olivine −14.02 > perovskite −16.59 (untrained OnT: layered oxide, wrong)"]),
          ("Battery role", ["positive electrode −13.59 > negative −22.93 (untrained OnT: negative, wrong)"])]
    prev = None
    for i, (t, l) in enumerate(ex):
        b = D.box(48 + i * 507, 1778, 476, 98, t, l, "code" if i == 0 else "kont")
        if prev:
            D.edge([P(prev, "r"), P(b, "l")])
        prev = b
    D.save(os.path.join(HERE, "G025_KOnt_Internal_Architecture"), "K-Ont internal architecture")


# =====================================================================================================================
def template():
    D = Diagram(2600, 1965, "K-Ont template generation",
                "From a chemical system to ranked crystal structures: K-Ont chooses known frameworks; chemistry rules build and check the structures; CHGNet selects; every step with its check against the previous method")
    legend(D, [("K-Ont (learned ranking)", "kont"), ("Chemistry rule", "chem"), ("Physics (CHGNet)", "phys"), ("Generative (optional)", "gen"), ("Data / resource", "data"), ("Check vs previous", "check")], 1340, w=196)
    P = D.P

    # ---------------- lane 0: resources
    D.lane(30, 100, 2540, 215, "0 · Prepared once — resources R1–R6 used by the steps below")
    res = [("R1  K-Ont retriever", ["data/runs/kont_fw_minimal_plain/final", "composition-only query → cosine over known materials", "trained on K-Ont-seen materials only (internal-architecture diagram, lane 5)"], "kont"),
           ("R2  Known-structure pool · 10,267", ["5,000 knowledge-graph + 5,267 extra Materials Project materials", "full sentence + CIF per material", "indexed by anonymous formula and O count"], "data"),
           ("R3  Host library · 254 hosts", ["single-metal Li–M–O oxides, E_hull ≤ 0.05 eV/atom, primitive ≤ 24 atoms", "lowest energy per formula + space group", "LiMO₂ 34 · Li₂MO₃ 25 · Li₂MO₂ 14 · LiM₂O₄ 13 · …"], "data"),
           ("R4  Bond floors · 451 real oxides", ["shortest distances in real MP Li–M–O oxides", "cation–O 1.70 Å · O–O 2.30 Å · cation–cation 2.30 Å", "real oxides pass 92.5%"], "chem"),
           ("R5  Reference hull · 2,566 entries", ["Materials Project GGA/GGA+U entries for Li–Al–Fe–Mn–Ni–V–O and its sub-systems", "pymatgen PhaseDiagram per chemical system"], "data"),
           ("R6  CHGNet force field", ["machine-learned interatomic potential (Deng et al., 2023)", "energies on the MP-corrected scale", "MAE 0.022 eV/atom on 60 known cathodes (Step 31)"], "phys")]
    w = (2504 - 5 * 16) / 6
    for i, (t, l, k) in enumerate(res):
        D.box(48 + i * (w + 16), 138, w, 162, t, l, k)

    # ---------------- lane 1: B1
    D.lane(30, 333, 2540, 180, "1 · B1 Formula generation  (abox/gen30k_compositions.py)")
    b1 = D.box(48, 371, 1290, 128, "Enumerate charge-balanced compositions for each chemical system", [
        "system = Li + 1–5 of {Al, Fe, Mn, Ni, V} + O (31 systems); integer amounts in lowest terms; ≤ 30 atoms per formula unit; Li 15–75% of cations; metals ≤ 8 / 6 / 4",
        "`keep if  Σ n_i·q_i(min) ≤ 2·n_O ≤ Σ n_i·q_i(max)     Li⁺  Al³⁺  Fe²⁺/³⁺  Mn²⁺/³⁺/⁴⁺  Ni²⁺/³⁺  V³⁺/⁴⁺/⁵⁺  O²⁻",
        "• each formula tagged with its anonymous formula and how many pool materials (R2) share it; formulas already in MP flagged"], "chem", badge="B1")
    b1o = D.box(1356, 371, 600, 128, "Output: compositions.json", [
        "4,463 formulas selected over 31 systems", "5 ternary 563 · 10 quaternary 1,500 · 10 quinary 1,500 · 5 senary 750 · 1 septenary 150",
        "~example: Li–Al–V–O → Li₃Al₃V₂O₁₀ · Li–Al–Mn–O → Li₃MnAl₃O₈"], "data")
    D.box(1974, 371, 578, 128, "Check", [
        "Standard charge-neutrality filter (SMACT-style): 229 selected formulas already exist in MP, so it yields real compounds; excludes Ni⁺, Mn⁷⁺",
        "6- and 7-element systems have no one-to-one template → Path B is required"], "check", tsize=12)
    D.edge([P(b1, "r"), P(b1o, "l")])

    # ---------------- lanes 2A / 2B
    def path(x0, lane_title, steps, color_kinds):
        D.lane(x0, 533, 1260, 790, lane_title)
        boxes = []
        for i, (badge, title, lines, kind, ex, chk) in enumerate(steps):
            y = 573 + i * 186
            b = D.box(x0 + 18, y, 740, 168, title, lines, kind, badge=badge)
            D.box(x0 + 776, y, 466, 66, "Example", [ex], "code", tsize=12, bsize=12.5)
            D.box(x0 + 776, y + 74, 466, 94, "Check", [chk], "check", tsize=12, bsize=12.5)
            if boxes:
                D.edge([P(boxes[-1], "b"), P(b, "t")])
            boxes.append(b)
        return boxes

    A = path(30, "2A · Path A — one-to-one templates  (abox/gen30k_templates.py)", [
        ("A2", "Candidates", ["anonymous formula = amounts without element names: Li₃Al₃V₂O₁₀ → A₃B₃C₂D₁₀",
                              "• oxide key = anonymous formula + O count, so O stays on O sites", "• candidates = pool materials (R2) with the same key and a different formula",
                              "~stage cands → template_candidates.json"], "chem",
         "A₃B₃C₂D₁₀ | O10 → 24 candidates",
         "Ceiling: the right framework is in the pool for 85.6% of 902 held-out materials (90.9% with R2); CrystaLLM's first sample is right 48.3%"),
        ("A3", "K-Ont ranking", ['`query: "Material: Li3Al3V2O10 (gen30k) · Type: substance · Chemical system: Al-Li-O-V · Sites: 36 (Li:6, Al:6, V:4, O:20)"',
                                 "• query and each candidate sentence encoded by R1 and L2-normalised", "`score = cos(q, c);  sorted;  top 30 kept",
                                 "~stage score (.venv) → template_scores.json"], "kont",
         "Li₃Ti₂V₃O₁₀ 0.908 · Li₃V₃Cr₂O₁₀ 0.841 · Li₃Ti₂Mn₃O₁₀ 0.780 (all P-1)",
         "First pick right (902 held-out): K-Ont 60.5% vs Hautier 52.1% (+8.4 [5.5, 11.2]). New formulas: first pick stable 51.8% vs random 43.3%"),
        ("A4", "Element substitution and cell scaling", ["• pair elements by amount in the formula, then by electronegativity",
                                                        "• replace species site by site; reject if the formula changes or O does not map to O",
                                                        "`V_new = V_old · Σ n·r³(new) / Σ n·r³(old)        r = atomic radius", "~substitute() in gen30k_templates.py"], "chem",
         "Ti → V, V → Al, Li → Li, O → O · 191.3 → 174.7 Å³",
         "Same accuracy as Hautier's placement (60.4%) and an oxidation-state-aware rule (60.3%) vs ours 60.5%: errors come from the framework choice"),
        ("A6", "Bond check and de-duplication", ["`stretch = max( floor / shortest distance )  over cation–O, O–O, cation–cation  (R4)",
                                                 "• ≤ 1: keep · ≤ 1.10: rescale the cell, record the stretch · > 1.10: reject",
                                                 "• StructureMatcher (ltol 0.2, stol 0.3, 5°) removes duplicates; ≤ 5 per formula in K-Ont order",
                                                 "~stage build → templates/*.cif + templates_manifest.json"], "chem",
         "shortest distance 1.79 Å · stretch 1.0 · kept as G025-Li-Al-V-O-0115",
         "The earlier 0.5 Å clash check let through structures only 54% physical; with the floors 100% of the release passes")], None)
    B = path(1310, "2B · Path B — host-based templates, mixed-site  (abox/gen30k_mixed.py)", [
        ("B2", "Hosts with the same Li : M : O ratio", ["• hosts in R3 whose Li : M : O ratio matches the formula",
                                                        "• supercell multiplicities that keep ≤ 48 atoms", "• every split of the metal sites among the system's metals that charge-balances",
                                                        "~stages hosts, plan → mixed_hosts.json, mixed_plan.json"], "chem",
         "Li₃MnAl₃O₈ → ratio 3 : 4 : 8 → 9 hosts",
         "Needed because multi-metal formulas rarely have a same-pattern compound: host-based templates give 82.5% of the release, all 6- and 7-element systems"),
        ("B3", "K-Ont host ranking", ["• same retriever (R1) and composition-only query as A3", "`score = cos(q, host)",
                                      "• top 3 hosts built; every host for one-metal formulas", "~stage score (.venv) → mixed_scores.json"], "kont",
         "Li₃Mn₄O₈ (Cm) 0.754 · Li₃Mn₄O₈ (C2/m) 0.643 · Li₃Ni₄O₈ 0.588",
         "After relaxation the K-Ont host is lower in energy than a random host: +29.8 [19.3, 39.8] (300 formulas)"),
        ("B5", "Supercell and Ewald ordering", ["• supercell: all Hermite normal forms of multiplicity m; the most compact is kept",
                                                "• one average oxidation state per metal (same fraction of each allowed range)",
                                                "`F = Ewald matrix (unit charges, once per supercell);   E(q) = qᵀ F q",
                                                "• 32–64 random starts + greedy pair swaps; 3 lowest distinct orderings kept"], "chem",
         "3 Al + 1 Mn on 4 metal sites: one distinct ordering (all equivalent)",
         "Real ordering ranked 1st: 15.2% vs 6.4% random (+8.8 [6.2, 11.3], 657 known oxides); F equals pymatgen's Ewald sum (−462.5858)"),
        ("B6", "Volume, bond check, de-duplication", ["`V_new = V_host · Σ n·r³(new) / Σ n·r³(host)", "• same bond floors (R4) and ≤ 10% stretch as A6",
                                                      "• StructureMatcher de-duplication across hosts and orderings",
                                                      "• one metal (ternaries): plain swap M′ → M on every host (223 CIFs)"], "chem",
         "kept as G025-Li-Al-Mn-O-0399 · relaxed E_hull 0.029 eV/atom",
         "After relaxation the Ewald ordering is lower in energy than a random ordering for 130 of 300 formulas, higher for 13")], None)
    D.edge([P(b1o, "b", 0.25), (1506, 521), (603, 521), P(A[0], "t", 0.75)], "formulas with a same-pattern template", label_at=(1050, 521))
    D.edge([(1506, 521), (1957, 521), P(B[0], "t", 0.85)], "formulas with a same-ratio host", label_at=(1760, 521), arrow=True)

    # ---------------- lane 3: optional generative proposer
    D.lane(30, 1343, 2540, 140, "3 · Optional proposer — CrystaLLM-large  (abox/gen30k_large.py)", "#86215D")
    g = D.box(48, 1381, 1560, 88, "Generative proposals (switched on per chemistry)", [
        "`prompt = \"data_\" + formula × Z   (Z ∈ {1, 2, 4}, ≤ 40 atoms) · 201.7 M parameters · T = 0.8, top-k 10 · 5 samples per formula",
        "• each sample: parse → composition check → bond floors (A6) → de-duplication → candidate set"], "gen", dashed=True)
    D.box(1626, 1381, 926, 88, "Check", [
        "Known materials: one answer right 61.7% → 69.3% with CrystaLLM (+7.6). New Li-oxide formulas: +2.5 [0.0, 5.8] at 16–97 s per sample → off for the 30k set"], "check", tsize=12.5, bsize=12.5)

    # ---------------- lane 4: B7
    D.lane(30, 1503, 2540, 225, "4 · B7 Physics-based selection  (abox/gen30k_audit.py · abox/gen30k_rerank.py)", "#4C3577")
    ks = [("Candidate set per formula", ["A6 + B6 outputs (+ CrystaLLM samples when on)", "K-Ont rank and score carried along"], "data"),
          ("Single point (R6)", ["`e₀ = E_CHGNet(s) / N", "for every candidate; no relaxation"], "phys"),
          ("Rank by e₀, relax the top 3", ["`FIRE, fmax 0.1 eV/Å, ≤ 300 steps", "~2.5 s each on the GPU; records e₁, steps, ΔV"], "phys"),
          ("Pick", ["`ŝ = argmin e₁", "K-Ont rank breaks ties ≤ 10 meV/atom (known-material pipeline)"], "phys"),
          ("Stability (R5)", ["`E_hull = e₁ − E_hull-ref(composition)", "stable if ≤ 0.1 eV/atom"], "phys")]
    wk = (2504 - 4 * 34) / 5
    prev, kbox = None, []
    for i, (t, l, k) in enumerate(ks):
        b = D.box(48 + i * (wk + 34), 1541, wk, 92, t, l, k)
        if prev:
            D.edge([P(prev, "r"), P(b, "l")])
        prev = b
        kbox.append(b)
    D.box(48, 1645, 2010, 68, "Check (400 new one-to-one formulas, share stable ≤ 0.1 eV/atom)", [
        "random 43.2% → K-Ont first pick 51.7% → CHGNet single-point 63.2% → + relax top 3 68.0% (pool ceiling 69.5%).  Known materials (300): full system 70.7% vs CrystaLLM × 8 + CHGNet 63.7%"],
        "check", tsize=12.5, bsize=12.5)
    D.edge([P(A[-1], "b"), (418, 1333), (40, 1333), (40, 1587), P(kbox[0], "l")])
    D.edge([P(B[-1], "b"), (1698, 1333), (418, 1333)], arrow=False)
    D.edge([P(g, "b", 0.15), (P(g, "b", 0.15)[0], 1541)], dashed=True)

    # ---------------- lane 5: release
    D.lane(30, 1748, 2540, 203, "5 · Release and hand-off  (abox/gen30k_package.py)")
    wz = (2504 - 3 * 20) / 4
    z = [D.box(48, 1786, wz, 150, "Selection", ["• knowledge sources interleaved best-first (K-Ont rank, Ewald rank)", "• round-robin over formulas; quota 970 per system",
                                                  "• cross-source de-duplication", "• formulas already in Materials Project flagged (286 formulas, 1,170 CIFs)"], "chem"),
         D.box(48 + (wz + 20), 1786, wz, 150, "Release: 26,193 CIFs", ["970 × 26 multi-metal systems + 973 ternary", "4,595 one-to-one · 21,598 host-based",
                                                                         "10,675 formulas · 1,089 known frameworks", "100% pass the bond floors (R4)", "~data/gen30k/release/<system>/*.cif"], "out", lw=1.8),
         D.box(48 + 2 * (wz + 20), 1786, wz, 150, "manifest.csv — one row per CIF", ["`id · system · formula · formula_in_MP", "`source · template_id / host_id",
                                                                                     "`kont_rank · kont_score · cell_stretch", "`supercell · metal_counts · ewald_rank · path",
                                                                                     "~every structure traceable to a known framework and the score that chose it"], "code"),
         D.box(48 + 3 * (wz + 20), 1786, wz, 150, "Hand-off", ["• B7 on the full release (next step, ~1 day GPU)", "• DFT on the top ~100 by E_hull (planned, needs a server)",
                                                               "• head-to-head with a diffusion generator on the same formulas and checks (planned)"], "out")]
    D.edge([(40, 1587), (40, 1883), P(z[0], "l")])
    for a, b in zip(z, z[1:3]):
        D.edge([P(a, "r"), P(b, "l")])
    D.edge([P(kbox[-1], "b"), (P(kbox[-1], "b")[0], 1786)], "planned: B7 on the release", dashed=True, label_at=(P(kbox[-1], "b")[0], 1738))
    D.save(os.path.join(HERE, "G025_KOnt_Template_Generation_Detailed"), "K-Ont template generation")


if __name__ == "__main__":
    internal()
    template()
