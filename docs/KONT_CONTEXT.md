# K-Ont — complete project context

> **Living document.** This file and its companion deck (`docs/G025_KOnt_Complete.pptx`) are updated after every new
> experiment. Last updated **7 November 2026** (covers BUILD_LOG Steps 0–68). It merges and extends three earlier
> documents: the research-update deck *"K-Ont: Extending OnT to a Battery-Materials Knowledge Graph" (v4, 23 Sep 2026,
> for Eswar Sir)*, the report *"K-Ont vs OnT — Heart Disease Verification"*, and the deck *"K-Ont Template Generation"*
> (26 Oct 2026). Detailed day-by-day notes: `docs/BUILD_LOG.md`.

**Project:** Knowledge-Driven Representation and Analysis of Battery Cathode Materials for Accelerated Discovery
(Team 25, 23CSE498, Amrita Vishwa Vidyapeetham, Coimbatore). Guide: Dr. Gowtham R (CSE). Co-guide: Dr. M. Ulaganathan
(Physics). Team: Akshay KS, R.D. Tarun, S Ajeth, Sarvesha NK, Shantharam P. K-Ont work: Shantharam P.
Code: GitHub organization **Battery-Cathode-Discovery** — repos **K-Ont** (this work) and **battGPT** (ontology + KG).

---

## Contents
1. [The one-paragraph summary](#1-the-one-paragraph-summary)
2. [Background: OnT and hyperbolic ontology embedding](#2-background-ont-and-hyperbolic-ontology-embedding)
3. [The battGPT ontology and knowledge graph](#3-the-battgpt-ontology-and-knowledge-graph)
4. [K-Ont: the method (six steps)](#4-k-ont-the-method-six-steps)
5. [Part 1 — 250 materials: leaks found, structure link made learnable](#5-part-1--250-materials)
6. [Part 2 — 1,000 materials with polymorphs: shortcuts exposed](#6-part-2--1000-materials-with-polymorphs)
7. [Part 3 — 5,000 materials (K-Ont v2): every pass criterion met](#7-part-3--5000-materials-k-ont-v2)
8. [Second domain: heart disease](#8-second-domain-heart-disease)
9. [Third domain: PE malware](#9-third-domain-pe-malware)
10. [Part 4 — from K-Ont to crystal structures (Steps 25–61)](#10-part-4--from-k-ont-to-crystal-structures)
11. [The final system: K-Ont template generation](#11-the-final-system-k-ont-template-generation)
12. [Headline results](#12-headline-results)
13. [What did not work, and why that matters](#13-what-did-not-work-and-why-that-matters)
14. [Limitations, open questions, next steps](#14-limitations-open-questions-next-steps)
15. [How the team's tracks fit together](#15-how-the-teams-tracks-fit-together)
16. [Reproducibility: code, data, commands](#16-reproducibility-code-data-commands)
17. [Glossary](#17-glossary)
18. [Version history of this document set](#18-version-history)

---

## 1. The one-paragraph summary

OnT (Yang et al., ISWC 2025) is a language model that embeds the *classes* of an ontology in hyperbolic space (a
Poincaré ball) so that "is a kind of" becomes geometry. It cannot embed the *individuals* of a knowledge graph — the
actual materials. **K-Ont** extends OnT to individuals: every material, crystal and element of our battery knowledge
graph (built from the Materials Project by the battGPT pipeline) is written as a short English description and trained
together with the ontology's axioms. Tested honestly — held-out materials, untrained baselines, probing for shortcuts —
it types unseen materials and crystals at 99.7–100 %, learns structure family and battery role from chemistry
(98.8 %, 100 %), keeps the ontology's hierarchy (MRR 0.97) and keeps OnT's GALEN benchmark score. Applied to crystal
generation, K-Ont **retrieves known frameworks** for a new composition ("templates"): right at the first attempt
**60.5 % vs 48.3 %** for a fine-tuned CrystaLLM; combined with CrystaLLM and a CHGNet energy pick, one final answer is
right **69.3 % vs 63.7 %** (70.7 % with a knowledge tie-break); on 199 novel cathode compositions the templates gave
lower-energy structures for 34 and higher for none, 32 of 34 confirmed by an independent energy-above-hull calculation.
Injecting the same knowledge *inside* the language model (soft prompts, adapters, hard prompts, an editor) adds at most
~2–3 points — a measured, explained negative result.

---

## 2. Background: OnT and hyperbolic ontology embedding

**Why a model must read text *and* respect hierarchy.** Ontology classes carry meaning in their names ("delithiated
high-nickel layered oxide"), and relations encode logic. A plain language model understands the words but not formal
rules ("a spinel is a kind of oxide structure"); a knowledge-graph embedder (TransE, RotatE, Box²EL) respects rules
but only sees IDs and cannot read a new description. **OnT does both:** it verbalises ontology axioms into English,
encodes them with a sentence encoder (all-MiniLM-L12-v2, 384 numbers per concept), and maps them into a curved space
whose geometry keeps the rules.

**Why a curved space — the Poincaré ball.** Hierarchies branch: few general ideas, many specific ones; node count grows
exponentially with depth. Flat space runs out of room; in a Poincaré ball the room grows exponentially towards the
edge, a natural fit for a tree. **Centre = general** ("substance"), **middle = families** ("spinel structure"),
**edge = specific** (LiTi₂O₄). Distance from the centre acts as depth.

**How OnT decides that x is a kind of y:**

    score(x ⊑ y) = − [ d(x, y) + λ · ( ‖y‖ − ‖x‖ ) ]

- `d(x, y)`: hyperbolic distance — small when the concepts are on the same branch.
- `‖y‖ − ‖x‖`: distance from the centre — a true parent sits nearer the centre; otherwise the score is penalised.
- **Relations as rotations:** "x has structure y" is learned as a rotation of y; x should land close to it.
- Losses: a contrastive hierarchy loss + a centripetal loss (OnT's own code, reused unchanged except for one opt-in
  addition, in-batch negatives — §5).

**GALEN** is a large medical ontology (anatomy, diseases, procedures, in OWL) used as a standard benchmark for
ontology embeddings. OnT's published starting model, **OnT-MiniLM-L12-galen**, is trained on it. We use GALEN as an
outside check that K-Ont stays a general ontology encoder after battery training (prediction = rank held-out axioms'
parents; inference = recover facts that follow logically).

**Related encoders and their gaps** (from the review slides): BoxEL / Box²EL (TBox + ABox, no text, no numbers);
SimKGC, KEPLER (language model + KG, no ontology semantics); RotatE (structure only). None combines TBox semantics +
ABox individuals + scientific attributes, which is the gap K-Ont addresses (OnT is the encoder we extend).

---

## 3. The battGPT ontology and knowledge graph

### 3.1 Ontology (battGPT v0.3.2, OWL 2 DL)
Extends **EMMO** (European Materials Modelling Ontology) and **BattINFO**; reuses EMMO's mature domain-battery,
domain-electrochemistry and domain-chemical-substance; does not import the draft domain-crystallography (v0.1.0).
894 triples, 32 classes, 28 object / 30 datatype properties; checked with ELK (EL profile) and HermiT. Pre-release
namespace on the documentation site: `https://ontology.amrita.edu/battgpt/kg#` (the repo still uses
`https://w3id.org/battgpt/kg#`).
- **Extension I — crystallographic structure:** CrystalStructure, UnitCell (a, b, c, α, β, γ), SpaceGroup, Site
  (fractional x, y, z), Species → emmo:ChemicalElement, CoordinationGeometry, reified CrystalBond (source/target site,
  distance, method), DFT properties (BandGap, FormationEnergy, EnergyAboveHull, Bulk/Shear modulus).
- **Extension II — StructureFamily:** oxide (layered, spinel, rock salt), polyanion (olivine, NASICON), garnet,
  perovskite, sulfide (LGPS-type, argyrodite); 9 pairwise-disjoint leaves.
- **Reused battery chemistry:** electrode roles (positive/negative electrode, electrolyte, separator) and cell
  quantities.
- **Competency questions:** unit cell & space group; sites, species, coordination; bonds; DFT properties; structure
  family (unique, reasoner-checkable); functional role; cell properties.

### 3.2 The population pipeline (battGPT `scripts/populate_kg_ont.py`), six stages
| Stage | What it does (tool) |
|---|---|
| 1 Select | Li/Na materials within 0.15 eV/atom of the hull, ≤ 40 atoms, 2–5 elements; one entry per formula (stable first); fill order: curated → family-labelled → polymorph groups (≤ 3 per formula, within 0.05 eV/atom, to 25 %) → most stable, up to the cap (Materials Project search) |
| 2 Fetch | Structure, band gap, formation energy, stability, Fermi level, magnetisation, density, volume, elastic moduli; voltage and capacity from MP electrode data; cache first, retry 30 s–4 min, stop rather than write a placeholder (mp-api) |
| 3 Analyse | Space group (0.1 Å tolerance), unit cell, sites, bonds (CrystalNN, VoronoiNN fallback), oxidation states (bond valence), charge balance (SMACT); metals get no charges rather than a wrong guess (pymatgen) |
| 4 Label | Structure family: curated list, else a rule needing atom ratio **and** space group (olivine = ABPO₄ in Pnma); no match → no label. Role: curated list, else a composition rule (Li/Na + transition metal + O/P/S/F → cathode). Every label records its route |
| 5 Build | Every fact as RDF triples in battGPT + EMMO + BattINFO vocabulary; fixed IRIs (re-runs never duplicate); numbers as value + unit (QUDT); provenance on every node (rdflib). LiFePO₄ alone = 176 nodes |
| 6 Validate & export | Required links, positive lattice values, provenance, re-read cleanly; Turtle, RDF/XML, JSON-LD + catalog for offline Protégé |

Worked example — **LiFePO₄ (mp-19017)**: band gap 3.92 eV, formation energy −2.48 eV/atom, 0.000 eV/atom above hull,
3.68 g/cm³, 3.50 V, 170 mAh/g; Pnma (#62), a = 10.24, b = 5.97, c = 4.65 Å, 28 sites (4 Li, 4 Fe, 4 P, 16 O), charges
Li⁺ Fe²⁺ P⁵⁺ O²⁻, Li octahedral (6 bonds), SMACT charge-neutral; family olivine (curated); role positive electrode.

### 3.3 Graph sizes over time
| Graph | Materials | Triples | Notes |
|---|---|---|---|
| Starting point (Step 1) | 10 cathodes | — | the 9.6 M-line graph of the original design doc no longer existed |
| Demo (Protégé) | 5 (LiFePO₄, LiCoO₂, LiMn₂O₄, Na₃V₂(PO₄)₃, LiTi₂O₄) | 70,323 | 128 sites, 576 bonds, 0 errors; faculty-verification checklist |
| Part 1 | 250 | 325,138 | 55 with family, 105 with role; every formula unique |
| Part 2 | 1,000 | 1,202,425 | 102 polymorph groups (251 materials); 436 family, 538 role |
| Part 3 | **5,000** | **5.6 M** | 527 polymorph groups (1,250 materials); first build invalid (DNS outage → 52 empty cells), rebuilt with retry-or-stop |
| Extension (Step 56) | +5,267 | built in chunks (`--ids-file`) | template pool only; laptop RAM 15.7 GB |

Ontology coverage fix (Step 24): 8 terms MP could fill but the pipeline did not (property subclasses, oxidation
states via BVAnalyzer, SMACT validity, crystal-system link, live electrode data) — 79/91 ontology terms used after.

---

## 4. K-Ont: the method (six steps)

| Step | What | Key detail |
|---|---|---|
| 1 Extract | Walk the RDF graph (rdflib): material → crystal → unit cell → sites → elements, one record per material (`entities.json`) | Physically impossible values dropped (e.g. bulk modulus −4,729.5 GPa; 6 materials) |
| 2 Verbalise | One "Label: value" line per fact; two variants: **full** (with 3D geometry) and **no-geometry** | Fits the 256-token limit (longest 245) |
| 2b Literals | Channel 1: into the sentence (fixed rounding; impossible values omitted). Channel 2: a separate standardised number list (19 numbers full / 10 no-geometry), not trained on | A text model reads "0.00" and "8.00" as similar; properties missing for > 50 % of materials are left out, not zero-filled |
| 3 Training rows | **is-a rows** (child, parent, one negative — OnT reads only the first) and **relation rows** (concept, relation, target) | 250 run: 3,125 is-a rows, 402 relation rows; each material gets 5 easy negatives + 1 hard (a same-chemistry crystal) |
| 4 Merge | With the ontology's own rows from DeepOnto | Identical class words checked; 16 broken rows removed (the sampled "wrong answer" was right); 250 run: 6,257 is-a, 804 relation rows; from 5,000: ontology rows a fixed 15 % |
| 5 Train | OnT's own losses, unchanged model; start from OnT-galen | Batch 32, 3 epochs, ~9 min (250); start loss ~8 vs 14.6 from plain MiniLM |
| 6 Check | Hide materials entirely (20 %), always score the untrained model too | Main score MRR: 1 ÷ rank of the right answer, averaged |

Row counts, 250 run: materials 250 × 6 = 1,500; crystals 250 × 5 = 1,250; elements 75 × 5 = 375; ontology 174 × 18 =
3,132 → 6,257 is-a. Relations: has structure 250, belongs to electrode 97, has structure family 55, ontology 3 × 134
= 402 → 804.

Hardware: started on a Mac (CPU/MPS), moved to an RTX 4060 laptop (8 GB) — ~35× faster; the "MPS bug" was activation
memory (Step 15).

---

## 5. Part 1 — 250 materials
- **Finding 1 — the test was answering itself.** Each crystal sentence began "Crystal: LiTi2O4 (mp-5670)", so the
  *untrained* baseline already found the right crystal 98.8 % of the time. Lines removed one at a time; after the fix
  the untrained score fell to 12 % (2 % no-geometry). Earlier scores on this task were meaningless.
- **Finding 2 — the structure link was not learned.** Trained MRR 0.139 on unseen materials (random 0.089; untrained
  0.537). Cause, from OnT's loss code: relation negatives are borrowed from the batch's is-a rows — 96 % class labels
  ("space group"), only 4 % another crystal.
- **The fix — in-batch negatives:** the crystal of another row in the batch becomes the wrong answer (never a class
  name, never an identical sentence). Opt-in patch to OnT (`patches/ont_exist_inbatch_negatives.patch`).

| Unseen materials (51) | Full before | Full after | No-geom before | No-geom after |
|---|---|---|---|---|
| typed "substance" | 100 % | 100 % | 100 % | 100 % |
| finds its own crystal (MRR) | 0.139 | **1.000** | 0.278 | **0.660** (max 0.724) |
| among same-chemistry crystals | 0.715 | 1.000 | 0.896 | 1.000 |

- **Probing the perfect score:** removing the material's geometry 1.00 → 0.99; shuffling lattice numbers 50/51 still
  right; **shuffling unit-cell contents → 12/51** — it matches formula ↔ unit-cell contents (LiTi₂O₄ ↔ Li:2, O:8,
  Ti:4). Caveat: every formula is unique at 250. No-geometry relies on symmetry labels (removing them → 0.093).
- **Teammate's parallel implementation (Steps 20–21, akshayks13/FYP_K-OnT):** same data, verified; his relation
  numbers were leaks (untrained 0.895; role accuracy = majority share without the label line). Head-to-head on
  leak-free sentences: ours (relation rows + in-batch negatives) MRR 1.000 vs his is-a rows 0.863–0.948 (full); equal
  on no-geometry (0.651 of 0.724); combining adds nothing.

## 6. Part 2 — 1,000 materials with polymorphs
Polymorph = same formula, different crystal (e.g. LiVO₂ in Fd-3m and P2/c). 803 trained / 197 held out, each
polymorph group on one side.

| Unseen (197) | Untrained | Trained | Random |
|---|---|---|---|
| ontology rules, parent first (MRR) | 0.28 | **0.97** | 0.17 |
| material typed "substance" | 0 % | **100 %** | — |
| crystal typed "crystal structure" | 98 % | 71 % | — |
| finds its own crystal (MRR among 197) | 0.33 | 0.985 | 0.03 |
| among same-chemistry crystals | 0.71 | 0.94 | 0.55 |

- **Finding 3 — polymorphs:** 0.976 with the shared lines, **0.651 (= random) without them**; retraining without them
  (Step 23): still random. Properties (band gap, energy, magnetisation) do not separate polymorphs.
- **Finding 4 — family and role were copied:** role 100 % → 85 % with the line hidden (always-cathode 84 %; 1 of 15
  anodes); family 100 % → 44 % (always-NASICON 47 %).
- **Finding 5 — crystals drift to family classes:** only 71 % typed right; 35 % of all crystals nearest a family
  class (181 at "polyanion structure family").
- **Genuinely learned:** the ontology's rules (MRR 0.28 → 0.97), material typing, composition-based crystal link.
- **Discussion — must K-Ont tell polymorphs apart? No:** they are in the data (527 groups at 5,000), their properties
  barely differ (within 0.05 eV/atom), and the graph already records each material's crystal — keep them, don't score
  on them.

## 7. Part 3 — 5,000 materials (K-Ont v2)
Changes (all opt-in flags): family and role lines removed from sentences; crystals get the family classes as wrong
answers; the 13 family/role individuals typed under their class; ontology rows a fixed 15 % (63× instead of ~360×);
3,982 trained / 1,018 held out. Pass criteria fixed before the run.

| Unseen (1,018) | 1,000 run | **5,000 run** | Pass if |
|---|---|---|---|
| material typed "substance" | 100 % | **100 %** | ≥ 95 % ✓ |
| crystal typed "crystal structure" | 71 % | **99.7 %** | ≥ 95 % ✓ |
| ontology rules (MRR) | 0.97 | **0.97** | ≥ 0.9 ✓ |
| battery role, no label line | 85 % | **100 %** (all 64 anodes) | > 84 % ✓ |
| structure family, no label line | 44 % | **98.8 %** | > 47 % ✓ |

Caveat: labels come from rules over formula and symmetry, so K-Ont learned the graph's rules from chemistry, not lab
measurements.

**Ablation (Step 54):** without the ontology's TBox axioms, material/crystal typing falls to **64 %** and TBox MRR
from 0.97 to **0.31**; roles and families (from relation facts) survive — the ontology is what gives type reasoning.

---

## 8. Second domain: heart disease
UCI Cleveland, 303 patients, 13 features, binary label (139/164); heart ontology (32 classes, 5 relations) + KG
supplied by the guide. Diagnosis link removed everywhere; K-Ont retrained inside each of 10 folds (5-fold × 2) on that
fold's training patients only; vectors → tangent space → PCA 16. Classifiers: LogReg, RF, RBF-SVM, HistGB, MLP.
- **As a representation, K-Ont > OnT: +2.2 AUC** (mean of 5 models; 4 of 5 significant). OnT can only concatenate a
  patient's 5 categorical concepts (age, pressure etc. are lost; 76 distinct points for 303 patients); K-Ont embeds
  the whole record (303 distinct), places **100 %** of unseen patients under "patient" (OnT: "disease status"), beats
  chance on all 5 relations.
- **Complete table + embedding:** no gain (−0.5 AUC on average) — the KG holds the same 13 facts.
- **Few labels (10 %):** −4.0 AUC — 16 extra numbers on 24–120 patients overfit.
- **Missing columns (chest pain, thallium, vessels hidden):** **+4.3 AUC, 5 of 5 significant** — the embedding brings
  the missing information back; K-Ont edges OnT because OnT cannot hold numeric facts.
- **Honest control:** an untrained encoder reading the same sentence does about as well → the gain comes from
  embedding each patient as an individual (which K-Ont makes possible), not from K-Ont's extra training on this
  shallow ontology.

## 9. Third domain: PE malware
orbis-security pe-malware-ontology: 1,000 Windows programs (500 malware, 500 benign); each file an individual with
actions (kill process, write to file…), file features, sections; ontology 195 concepts, 189 axioms, 5 relations.
Same protocol as heart (encoder context raised to 512 tokens for all encoders, opt-in `ONT_MAX_SEQ`).
- KG facts as a table already give AUC 0.91–0.95 (random forest 0.947).
- Adding K-Ont: +0.001 to +0.004 AUC (significant only for the MLP); not over the raw table.
- K-Ont alone beats the untrained encoder by +0.02–0.03 AUC (4/5 significant) but is slightly below OnT's
  concept-group features (−0.004 to −0.034).
- **Lesson across three domains:** K-Ont's KG training improves the embedding; it adds value to a predictor only when
  the predictor's input lacks the graph's information.

---

### 9b. Public RDF benchmarks: MUTAG and AIFB (Step 73)
Same protocol as heart, on two graphs we did not build (R-GCN benchmark copies; `bench/kont_rdf.py`).
- **MUTAG** (340 compounds, mutagenic or not): unseen compound typed under its class K-Ont **100%** vs OnT 39.4%;
  as a classifier feature OnT's concept vectors are better (AUC −0.01 to −0.07 for K-Ont; significant for random
  forest and SVM).
- **AIFB** (176 researchers, 4 research groups): typing K-Ont **80.4%** vs OnT 0%; as a feature K-Ont beats OnT in all
  five classifiers (+0.02 to +0.08 AUC, 4 of 5 significant).
- Neither beats an untrained encoder on the same sentence. Across battGPT, heart, MUTAG and AIFB: K-Ont always wins at
  placing unseen individuals in the ontology; as a classifier feature it wins on heart and AIFB and loses on MUTAG
  (and PE malware).

### 9c. Experiment A: OnT's own benchmark extended to individuals (Step 80)
OnT's ranking tasks and score (MRR, H@1, H@10, MR, filtered), applied to individuals, on five datasets (DBpedia,
WordNet, AIFB, MUTAG, battery), seen and unseen individuals, 3 seeds, identical training budget for every arm. Baselines:
OnT as released, OnT trained on the TBox, and OnT + Box2EL rewrite (individual = one-member class named by its label,
rows from OnT's own data-preparation rules). Code `expA/`.
- **Unseen individuals from text:** K-Ont **0.93** vs 0.61 (released OnT) vs 0.33 (rewrite) on DBpedia typing;
  **0.77** vs 0.58 / 0.34 for classes with no training individuals; WordNet typing 0.51-0.56 vs ≤ 0.36, part-of
  0.56-0.63 vs ≤ 0.40. All intervals well clear of zero.
- **Where names already identify the target** (AIFB, MUTAG, battery) K-Ont ≈ the rewrite: battery 0.95 vs 0.93-0.94
  (+0.016, significant), AIFB typing/inference ties, MUTAG unseen −0.026 (significant, small). Both far above OnT.
- **GALEN** prediction kept (K-Ont 0.32-0.335 vs 0.339), the same small cost as the other arms.
- **Weak point found and fixed:** plain K-Ont lost DBpedia type inference to OnT trained on the TBox (0.40 vs 0.72).
  **Final recipe = K-Ont + one training row per entailed ancestor class** (reasoner closure, same budget), run on all
  five datasets: inference DBpedia 0.74 (vs 0.72), AIFB 0.88 (vs 0.61), WordNet 0.09 (vs 0.03); on the 17 test sets
  12 significant wins, 3 ties, 2 losses vs the strongest baseline (AIFB seen typing on 9 queries, MUTAG unseen −0.026),
  against 11 / 4 / 2 for plain K-Ont. Cost: direct types drop (WordNet −0.05 to −0.14, DBpedia unseen classes 0.77 →
  0.70) but stay above every baseline except AIFB seen typing. MUTAG and battery: no ancestors, model unchanged.

## 10. Part 4 — from K-Ont to crystal structures
Goal: generate crystal structures (CIFs) for **new** cathode compositions. Tools: **CrystaLLM** (a GPT that writes CIFs
token by token; small 26 M parameters, large 204 M; pre-trained by its authors on ~2.3 M CIFs from MP, OQMD, NOMAD),
**CHGNet** (machine-learned force field for relaxation/energy), pymatgen **StructureMatcher** (0.2 / 0.3 / 5°) to
decide "right structure". "Fine-tuned CrystaLLM" below = CrystaLLM-small fine-tuned on the **3,982 KG training
materials' CIFs** (no K-Ont input; the 1,018 held-out materials never seen).

| Step | What | Result |
|---|---|---|
| 25 | Phase A: space group from composition (RF vs OnT embeddings) | RF top-5 0.73; OnT embeddings add nothing |
| 26–27 | Phase C: CrystaLLM on 55 unseen cathodes (after fixing incomplete reference CIFs) | large finds 44/55 (composition), 50/55 (true space group) |
| 28 | Novel-cathode pilot | 658 parents → 965 novel SMACT-valid substitution children → 200 kept |
| 29–32 | KG chemistry priors (bond lengths, coordination, volume) to select samples | +8–10 pts over random pick, but CHGNet pick better; steered sampling no help |
| 33 | Seed CrystaLLM with a KG analogue's space group | framework compliance +26.9 pts; follows the analogue, right or wrong |
| 34–35 | KG-reward preference pairs (DPO) prepared | 512 pairs; corpus-layout bug fixed (loss 4.7 → 0.24) |
| 36 | K-Ont v2 at 5,000 | all criteria met (§7) |
| 37–38 | K-Ont vector as soft prefix / deep adapters | +0.6 / +1.1, not significant |
| 39 | K-Ont structure-free vectors to pick an analogue | worse than a composition rule |
| 40 | Counterfactual training so the generator must read the vector | steers (+21.4 pts retrieved vs random analogue) but −3.4 vs plain fine-tune; true-analogue ceiling +2.1 |
| **41** | **K-Ont-guided templates** (retrieve framework, substitute elements) | **60.5 % vs 48.3 %** at k = 1; 77.3 % within 8 with CrystaLLM |
| 42 | Retriever learning curve | K-Ont start helps only with 5 % of the data |
| 43 | One model: retention loss keeps the ontology while learning retrieval | works |
| 44 | Novel cathodes, templates + CrystaLLM-large | lower energy 34 / higher 0 of 199 |
| 45 | GPT pre-trained from scratch without test compositions | injection +1.5 [0.5, 2.5]; ceiling +2.7 |
| 46 | Framework relation trained natively in K-Ont | retrieves worse |
| 47 | Hautier data-mined substitution baseline | K-Ont +8.4 at k = 1 |
| 48 | One answer per material: 3 templates + 5 CrystaLLM, CHGNet pick | **69.3 % vs 63.7 %** (+5.7 [1.3, 9.7]) |
| 49 | GALEN benchmark | prediction kept, inference halved |
| 50 | Teammate's independent E_hull of the 34 | template more stable in 32 (1 tie, 1 loss); median 0.025 vs 0.087 eV/atom |
| 51 | Hard negatives in K-Ont's loss | retrieval up, typing collapsed |
| 52, 52b, **52c** | Retention variants | **52c (KG + GALEN + 23 relation phrases) keeps everything**; GALEN prediction 0.334–0.339 |
| 53 | Hard prompt (template's space group + cell) | 45.9 %, worse than the template |
| 54 | Ontology ablation | typing 64 %, TBox MRR 0.31 without axioms |
| 55 | Seeds | 52c stable across 3 seeds |
| 56 | Bigger KG (+5,267) | correct candidate available 85.6 → 90.9 %; found@3/@8 +3.4 |
| 57 | Learned picker over the 8 candidates | 70.5 vs 69.3, n.s.; misses are near-ties (< 10 meV/atom) |
| 58 | Template editor (CrystaLLM rewrites a template; ~118 k pairs) | 22.1 % / 11.4 % at k = 1; breaks correct templates |
| 59 | Oxidation-state aware site assignment | no gain (60.3 vs 60.5); 556/6,553 placements change |
| 60 | K-Ont as checker of CrystaLLM samples | +2.3 (K-Ont score), +3.5 [1.7, 5.4] (template space-group rule); no gain after CHGNet |
| **61** | **Staged pipeline + ablation + provenance** | full system **70.7 %**, +7.0 [2.3, 11.3] over CrystaLLM ×8 + CHGNet |

---

## 11. The final system: K-Ont template generation

**Offline (once):** battGPT ontology + KG → verbaliser → K-Ont training → framework-retrieval fine-tune ("has the
framework of": a material's structure-free description should match the full description of a known material with its
framework) with retention (KG sentences, 20,000 GALEN concepts, 23 relation phrases) → one retriever model (K-Ont-52c).
Template pool = KG materials with known structures (5,000 + 5,267).

**Per new composition (e.g. NaMnPO₄):**
1. **Candidates** — KG materials with the same anonymous formula (ABCD₄ → LiFePO₄, LiMnPO₄, …), different formula.
2. **Rank** — K-Ont scores each against the composition's structure-free description; a gradient-boosted ranker adds
   KG facts; top 3 kept.
3. **Substitute** — new elements on each framework's sites (matched by amount, then electronegativity); cell scaled by
   atomic radii → 3 templates. (An oxidation-state-aware version changes nothing: the simple rule is already
   chemically consistent.)
4. **CrystaLLM** — 5 more samples for frameworks the graph may lack.
5. **Validate** — composition, no atom clashes, sensible volume.
6. **Relax and pick** — CHGNet relaxes all 8; lowest energy per atom wins; within 10 meV/atom, K-Ont's ranking breaks
   the tie.
7. **Output** — ranked candidates with provenance (e.g. "template from NaH₂ClO₅ (mp-540550), K-Ont rank 3, valid,
   −4.757 eV/atom, picked").

Draw.io diagram: `docs/diagrams/G025_KOnt_Template_Generation.drawio`.

### 11.1 Basis and validity: Hautier ionic substitution

Template generation builds on an established idea: **data-mined ionic substitution** (G. Hautier, C. Fischer,
V. Ehrlacher, A. Jain, G. Ceder, "Data mined ionic substitutions for structure prediction", *Inorg. Chem.* 50 (2011)
656–663). That work mined the ICSD for which ions replace each other within the same structure (e.g. Li⁺ ↔ Na⁺,
Fe²⁺ ↔ Mn²⁺) and turned it into a probability model. The model ships in pymatgen (`SubstitutionProbability`) and is
used in Materials Project structure prediction. The chemistry behind it is that new compounds very often adopt a known
framework with similar ions swapped in.

K-Ont keeps the substitution step and changes how the framework is chosen:
- Hautier ranks frameworks by the most probable ion substitution. It needs oxidation states, which pymatgen guessed for
  77% of our targets.
- K-Ont ranks frameworks by the learned similarity between the composition's structure-free description and each
  known material.

Step 47 ran Hautier's model as a baseline on the same pool and the same 902 held-out materials (`abox/kg_substitution.py`):

| found@k | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|
| **K-Ont ranking** | **60.5** | 64.9 | 66.9 | 69.4 | 71.4 |
| K-Ont ranking, Hautier element placement | 60.4 | 65.0 | 67.0 | 69.5 | 71.7 |
| Hautier substitution probability | 52.1 | 60.3 | 64.5 | 68.1 | 70.1 |
| Composition-similarity rule | 51.3 | 53.7 | 55.8 | 57.6 | 60.8 |

K-Ont − Hautier: **+8.4 [5.5, 11.2] @1**, +4.5 [2.0, 7.0] @2, +2.3 [0.0, 4.7] @3, +1.3 (n.s.) @5 and @8.

What this shows:
- Hautier is a strong baseline once several frameworks are tried; K-Ont's gain is in picking the right framework
  first. This answers the question "isn't this just substitution?"
- Using Hautier's most probable mapping to place the elements changes nothing (60.4 vs 60.5), so our simple site rule
  already agrees with the data-mined chemistry. Step 59's oxidation-state-aware placement confirms this.
- A prediction counts as right only if StructureMatcher matches it to the known structure after CHGNet relaxation.
  On the novel cathodes, independent E_hull confirms 32 of the 34 templates as more stable.

### 11.2 Is the hyperbolic space meaningful? (Step 62)

The guide asked to see K-Ont's Poincaré ball and to check that individuals sit in it with the right meaning.
`abox/hyperbolic_proof.py` measures this with the model's own geometry. Outputs go to `data/hyperbolic_proof/`:
`report.json` and four figures, made by `abox/hyperbolic_plots.py`. The control is the starting model,
OnT-MiniLM-L12-galen, which never saw the battery graph. All results are on held-out items unless stated.

- **Depth follows the hierarchy.** Distance from the centre grows with ontology level:
  - tree roots 11.5–11.8;
  - families and roles 14.3;
  - leaf families 16.7;
  - elements 18.5, materials 18.8, crystals 19.0 (ball radius 19.6).

  Every subclass axiom has the child farther out than its parent: 16 of 16, against 12 of 16 before training. The
  rank correlation between depth and distance is 0.81 (base 0.67).
- **Individuals fall in the right branch.**
  - Crystals: the own family ranks first among the 9 family classes 95% of the time by plain distance (base 30%,
    majority 47%), and 98.8% through the learned relation.
  - Materials: the own battery role, 100% through the learned relation.
- **Neighbourhoods carry meaning.**
  - The 10 nearest crystals share the family 95% of the time (chance 33%, base 85%).
  - The 10 nearest materials share the role 100% of the time (chance 71%).
- **The space is faithful to the ontology graph.**
  - The ontology's 16 subclass edges can be rebuilt from distances alone with MAP 0.94 (random 0.24, base 0.40).
  - Path length vs distance: Spearman 0.83 (base 0.43).
- **Maps.** In the 2-D Poincaré maps, each point's radius is exact and only the angles are fitted to the pairwise
  distances.
  - K-Ont: cathodes and anodes lie on separate arcs, and each structure family has its own sector beneath its class.
  - The base model is one clump.
  - The 2-D map keeps only 3% of the true 10 nearest neighbours, so it is an illustration; the numbers above are the
    proof.

### 11.3 The 30k structure set (Steps 63–72)
Generation only (relaxation and screening are the teammate's). **Release v2: 26,193 CIFs**, 970 in each of the 26
systems with ≥ 2 metals (Li + 2–5 of Al, Fe, Mn, Ni, V + O); the 5 ternaries fall short (Li-Al-O 50 … Li-Mn-O 310),
10,675 formulas, 103 space groups. Every CIF comes from a real framework.
- **P1 formulas**: charge-balanced compositions (Li⁺ Al³⁺ Fe²⁺/³⁺ Mn²⁺/³⁺/⁴⁺ Ni²⁺/³⁺ V³⁺/⁴⁺/⁵⁺ O²⁻).
- **K-Ont templates (4,595)**: the K-Ont retriever ranks known frameworks for each formula; Hautier-style substitution.
- **Mixed-site templates (21,375)**: a known single-metal Li oxide host (chosen by K-Ont) is enlarged and the
  system's metals are ordered on its metal sites by lowest Ewald energy; the only source for senary / septenary.
  Backtest on 657 known multi-metal oxides: right ordering at found@1 15.2 % vs 6.4 % random (+8.8 [6.2, 11.3]).
- **Host substitution (223, ternaries)**: a known single-metal Li oxide with its metal replaced.
- **Bond check (Steps 67–68)**: v1 (30,070 CIFs) used a 0.5 Å clash check only; against bond floors from 451 real
  Materials Project Li–M–O oxides (real pass 92.5%) it passed 54%: mixed-site 92.7%, templates 28.8%, CrystaLLM-small
  2.0%. v2 applies the floors (≤ 10% cell stretch allowed) in every build and drops CrystaLLM: 100% of v2 pass.
- **Delivery**: `data/gen30k/release/` (per-system folders, `manifest.csv` with provenance and `cell_stretch`) and
  zips in `data/gen30k/release_zips/` (`G025_gen30k_all.zip`, 23 MB). 286 formulas (1,170 CIFs) already in MP.
- **Audit of K-Ont's ranking (Step 69)**: several candidate frameworks per formula relaxed with CHGNet (400 template
  + 300 mixed-site formulas, 4,835 structures; E above the Materials Project hull). K-Ont's first pick relaxes lower
  than a random pick (templates +18.9 [10.0, 27.5], mixed +29.8 [19.3, 39.8], wins − losses) and than the lowest-E_hull
  pick. Share with E_hull ≤ 0.1 eV/atom: templates 51.8% K-Ont / 43.3% random / 41.0% hull rule; mixed 83.3 / 79.3 / 72.0.
  Weak points: rank does not predict bond validity (≈ 50% at every rank); on known oxides K-Ont picks the right host
  first 46.7% vs 42.9% random and 65.2% hull rule; K-Ont decides nothing for the 60% of mixed formulas with ≤ 3 hosts;
  template structures drop a median 144 meV/atom and change volume 7% on relaxation.
- **Stronger selection (Step 70)**: K-Ont proposes, CHGNet picks. One single-point CHGNet energy per candidate lifts
  the template stable share 51.7% → 63.2% (+11.5 [8.0, 15.2]); relaxing the top 3 and keeping the lowest gives 68%
  (ceiling of the pool 69.5%). Mixed-site: a small boosted-tree re-ranker 83.3% → 87.3%; top 3 relaxed 88–89%.
  With three candidates relaxed, K-Ont's three beat three random ones only slightly (templates +7.1 [−1.1, 15.4]),
  so the next gain has to come from the candidate pool. Not yet applied to the release.
- **CrystaLLM-large as a second proposer (Step 71)**: 5 samples per formula on 120 template + 20 mixed formulas.
  20.5% of template samples pass the bond floors (small model: 2%), 10.7% are distinct; mixed-site 7% and 2%, and
  the cells overflow the 8 GB GPU. Stable share: CrystaLLM-large alone 21.7% vs K-Ont's single pick 48.3%; added
  to K-Ont's top 3, 60.8% → 63.3% (+2.5 [0.0, 5.8]), test not met. Not a default proposer for new multi-metal Li
  oxides; the K-Ont + CrystaLLM + CHGNet result on known materials (Step 61) is unchanged.
- **Retriever fine-tuned on relaxed energies (Step 72)**: 5-fold by formula. Template stable share of the first
  pick 51.7% → 55.5% (+3.8 [0.0, 7.5]) starting from the K-Ont retriever, 60.8% (+9.0 [5.5, 12.8]) starting from
  the plain OnT encoder; mixed 83.3% → 86.3% for both. The gain comes from the energy labels, not from K-Ont's
  earlier training. A CHGNet single-point (63.2%) is still at least as good on templates.

- **MatterSim screen of both generators (Step 78)**: same 31 systems, relaxer and S.U.N. script. K-Ont 26,193: 100% on
  target, S.U.N. 53.5% (14,013); OS-conditioned MatterGen 31,744: 58.7% on target, S.U.N. 11.9% (3,780). K-Ont reuses 1,089 known frameworks; MatterGen is not bound to them (E_hull <= 0 is not a criterion). 17/20 MatterGen DFT-stable compositions (incl.
  Li3Mn2NiO6) are in the K-Ont formula set. Integrated design: K-Ont S.U.N. formulas + oxidation states condition
  MatterGen; K-Ont labelled S.U.N. structures extend the adapter's training data (runs pending).

## 12. Headline results
| Measure | Result |
|---|---|
| Unseen material / crystal typing (5,000 KG) | 100 % / 99.7 % |
| Family / role from chemistry, label lines removed | 98.8 % / 100 % |
| Ontology rules (TBox MRR) | 0.97 (0.31 without axioms) |
| GALEN prediction MRR (one model 52c vs OnT) | 0.334–0.339 vs 0.339 |
| Experiment A: unseen individuals typed from text, MRR (DBpedia / unseen classes / WordNet) | **0.93 / 0.77 / 0.56** vs released OnT 0.61 / 0.58 / 0.28, Box2EL rewrite 0.33 / 0.34 / 0.20 |
| Heart disease, K-Ont vs OnT as representation | +2.2 AUC; +4.3 when columns are missing |
| Templates, right at the first attempt (902 held-out) | **60.5 %** vs CrystaLLM 48.3, Hautier 52.1, composition rule 51.3 |
| Templates + CrystaLLM, any of 8 right | **77.3 %** vs 68.3 % |
| One final answer (300 materials) | 69.3 % (70.7 % with knowledge tie-break) vs 63.7 % |
| 30k generation set (v2) | 26,193 CIFs, 970 × 26 multi-metal systems + 973 ternary; 100 % pass real-oxide bond floors |
| 30k set, K-Ont's pick vs random, relaxed energy (CHGNet) | lower in +18.9 pts (templates), +29.8 pts (mixed); stable ≤ 0.1 eV/atom 51.8 % vs 43.3 %, 83.3 % vs 79.3 % |
| 30k set, K-Ont proposes + CHGNet picks (top 3 relaxed) | stable share 51.7 → 68 % (templates), 83.3 → 88 % (mixed) |
| 30k compositions, K-Ont pick vs CrystaLLM-large best of 5 (120 formulas) | stable 48.3 % vs 21.7 %; adding CrystaLLM-large to K-Ont's top 3: +2.5 [0.0, 5.8] |
| Retriever fine-tuned on relaxed energies (first pick, templates) | 51.7 → 55.5 % from K-Ont, 60.8 % from plain OnT |
| Novel cathodes (199) | lower energy 34 / higher 0; 32/34 confirmed; median E_hull 0.025 vs 0.087 eV/atom |

Stage-wise ablation (Step 61, 300 materials, one answer): CrystaLLM first sample 47.3 → ×8 + CHGNet 63.7 →
+ K-Ont retrieval **69.3** (+5.7, significant) → + validation 69.3 → + knowledge tie-break 70.0 / **70.7**.

## 13. What did not work, and why that matters
| Attempt | Result |
|---|---|
| K-Ont vector as prefix / deep adapters (37–38) | ≤ +1.1, n.s. |
| Counterfactual soft prompt (40) | steers framework, never beats plain fine-tune |
| True-analogue ceiling (40, 45) | +2.1 (CrystaLLM), +2.7 (from-scratch GPT) |
| Hard prompt (53) | 45.9 % < 60.5 % |
| Template editor (58) | 22.1 % |
| Retrieval by structure-free vectors (39) | worse than a composition rule |
| Hard negatives in K-Ont's loss (51) | typing destroyed |
| Learned picker (57), OS-aware placement (59) | no significant gain |

**Lesson:** knowledge tells a model *which framework* to use, but a language model must still write every coordinate,
which is where it fails. Knowledge helps most when the retrieved structure is used directly. CrystaLLM-large was used
only for generation, not injection (8 GB GPU; the from-scratch control was only feasible at small size).

## 14. Limitations, open questions, next steps
**Limitations**
- Family and role labels are rule-assigned → near-perfect scores partly reflect learned rules.
- For template choice alone, a plain encoder trained on the same KG relation does as well (60.5 vs 60.5); K-Ont's
  distinct value is one model that also reasons over the ontology.
- Templates cannot create frameworks missing from the graph (~9 % of targets); no templates for > 5-element systems.
- CHGNet with a 40-step relaxation for the pick; MatterSim could not be installed on Windows (no wheel, no compiler,
  no WSL).
- The novel-cathode E_hull check covers a CHGNet-selected subset; an unbiased random sample is still needed.
- Polymorphs cannot be told apart from properties (not a goal).

**Next steps:** feed knowledge-track structures into the oxidation-state aware MatterGen screening funnel (MatterSim
→ S.U.N. → DFT); unbiased DFT sample; mixed-site templates for 6–7-element systems; property prediction (voltage,
capacity) from K-Ont embeddings with the numeric channel z = [K-Ont vector ; scaled numbers]; competency questions as
SPARQL queries; OQuaRE ontology scoring; a fair 10 k-structure comparison with MatterGen on 31 Li-oxide systems.

## 15. How the team's tracks fit together
| Track | Inputs | Output |
|---|---|---|
| battGPT (ontology + KG) | EMMO, BattINFO, Materials Project | validated RDF graph |
| **K-Ont + CrystaLLM** (this file) | battGPT graph | ranked crystal structures with provenance |
| Oxidation-state aware MatterGen (teammate) | target chemical system (no KG input) | 1,200 → 29 DFT-stable novel candidates; **Li₃Mn₂NiO₆ synthesized and characterized by XRD** (281.74 mAh/g, 3.45–3.59 V — the review slide and the paper draft differ, E_hull 0.0227 eV/atom) |

Planned merge: knowledge-track structures enter the same MatterSim → S.U.N. → DFT screening; validated structures
become extra fine-tuning data for MatterGen. Documentation site (unlisted): https://g025-cathode-discovery.netlify.app

## 16. Reproducibility: code, data, commands
- **Repos:** `Battery-Cathode-Discovery/K-Ont` (fork of `Shan713/K-Ont`), `Battery-Cathode-Discovery/battGPT`
  (KG-growth code on branch `kont-grow-kg`).
- **Environments (Windows laptop):** `.venv` (OnT/K-Ont, needs `geoopt`), `.venv-crystallm` (CrystaLLM, pymatgen,
  CHGNet); JDK for DeepOnto; RTX 4060 8 GB.
- **K-Ont core:** `abox/extract.py`, `verbalize.py`, `numeric.py`, `rows.py`, `split.py`, `merge_datasets.py`,
  `phase5_checks.py`, `export_embeddings.py`; OnT patches in `patches/`.
- **Generation:** `kg_pool.py`, `kg_rerank.py`, `kg_retriever_ft.py`, `kont_framework.py`, `kg_template_gen.py`,
  `kg_condition3.py`, `scratch_gpt.py`, `kg_substitution.py`, `kg_pipeline_select.py`, `kg_picker.py`,
  `template_editor.py`, `kg_os_template.py`, `kont_checker.py`, **`kont_pipeline.py`** (`--stage validate | ablation |
  report --target <mp-id>`).
- **Other domains:** `heart/kont_heart.py`, `malware/kont_malware.py`; GALEN: `abox/ont_galen_eval.py`.
- **Large data** (not in git): `data/runs/` (trained models), `data/crystallm/`, `data/malware/`, battGPT `output/`.
- **Rules:** never print or commit the Materials Project key (battGPT `.env`); one GPU job at a time, no CPU pools
  during GPU training.

## 17. Glossary
**Embedding** — a concept's position (384 numbers). **Training row** — one example fact. **Loss** — penalty the model
lowers. **Negative** — a deliberately wrong answer. **Held-out set** — materials hidden from training. **MRR** — mean of
1 ÷ rank of the right answer. **TBox / ABox** — ontology classes and rules / individuals and their facts.
**Polymorph** — same formula, different crystal. **Template** — a known framework with the new elements substituted.
**found@k** — right structure among the first k attempts. **E_hull** — energy above the convex hull (stability).
**S.U.N.** — stable, unique, novel. **CIF** — crystallographic information file.

## 18. Version history
| Date | Document | Content |
|---|---|---|
| 23 Sep 2026 | Deck v4 "K-Ont: Extending OnT…" (Eswar Sir) | OnT premise, KG pipeline, K-Ont six steps, Parts 1–3 (to 5,000 KG) |
| Oct 2026 | Report "K-Ont vs OnT — Heart Disease Verification" | second-domain test |
| 26 Oct 2026 | Deck "K-Ont Template Generation" | architecture, workflow, generation results |
| **31 Oct 2026** | **This file + `G025_KOnt_Complete.pptx`** | all of the above merged; Steps 22–61, malware, staged pipeline added |
| 31 Oct 2026 | `G025_KOnt_Presentation.pptx` (27 slides) | compact presentation deck: idea, architecture, working, results, future work |
| 31 Oct 2026 | Both decks + §11.1 | slide and section on the Hautier substitution basis and its validity |
| 2 Nov 2026 | Both decks + §11.2, Step 62 | hyperbolic-space proof: Poincaré maps, depth, branch, neighbour and graph-faithfulness checks |
| 6 Nov 2026 | §11.3, Steps 63–66 | 30k generation: 30,070 CIFs over 31 Li-oxide systems (templates, mixed-site, CrystaLLM) |
| 7 Nov 2026 | §11.3, Steps 67–68 + 30k slide | bond check found v1 54% physical; v2 refill: 26,193 CIFs, all pass, CrystaLLM dropped |
| 11 Nov 2026 | §11.3, Steps 69–70 + audit slide | CHGNet audit of K-Ont's ranking in the 30k set; K-Ont proposes + CHGNet picks raises the stable share |
| 12 Nov 2026 | §11.3, Steps 71–72 + slide | CrystaLLM-large as second proposer (test not met); retriever fine-tuned on relaxed energies |
| 13 Nov 2026 | §9b, Step 73 + `G025_KOnt_Technical_Review.pptx` | MUTAG / AIFB comparison; formal technical review deck (43 slides, code-reference slide per part) |
| 26 Nov 2026 | §9c, Step 80 | Experiment A: OnT's benchmark on individuals, 5 datasets × 3 arms × 3 seeds, GALEN check |
