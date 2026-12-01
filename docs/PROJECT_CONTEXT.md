# K-Ont project: current context (for outside review)

**Project:** Knowledge-Driven Representation and Analysis of Battery Cathode Materials for Accelerated Discovery
**Team 25**, B.Tech CSE final-year project (23CSE498), Amrita Vishwa Vidyapeetham, Coimbatore. Guide: Dr. Gowtham R (CSE); co-guide: Dr. M. Ulaganathan (Physics).
**Status date:** 26 October 2026. Everything runs on one laptop (RTX 4060 8 GB, 15.7 GB RAM, Windows, no WSL).

We are asking for suggestions on: (1) how to make the knowledge (ontology + KG) measurably help crystal generation, (2) which further experiments would strengthen the paper, (3) anything we have missed or done wrongly.

---

## 1. The three parts of the project

| Part | What it is | Owner |
|---|---|---|
| **battGPT** | OWL 2 DL ontology extending EMMO / BattINFO (crystallography + a StructureFamily taxonomy) and a pipeline that populates a knowledge graph from Materials Project | us |
| **K-Ont** | Our extension of the OnT hyperbolic ontology encoder (Yang et al., ISWC 2025) from ontology concepts (TBox) to KG individuals (ABox); used for crystal-structure retrieval ("templates") next to CrystaLLM | us |
| **Oxidation-state aware MatterGen** | MatterGen diffusion model fine-tuned with adapters to condition on oxidation-state configurations; MatterSim → S.U.N. → DFT → electrochemistry screening. **Produced Li3Mn2NiO6, synthesized and XRD-characterized** (281.7 mAh/g, ~3.6 V, E_hull 0.0227 eV/atom) | teammate (separate track; does not use the KG) |

---

## 2. battGPT ontology and knowledge graph
- Ontology v0.3.2: 894 triples, 32 classes, 28 object / 30 datatype properties. Extension I: CrystalStructure, UnitCell, Site, Species, SpaceGroup, CoordinationGeometry, reified CrystalBond, DFT property classes. Extension II: StructureFamily taxonomy (oxide: layered, spinel, rock salt; polyanion: olivine, NASICON; garnet; perovskite; sulfide: LGPS-type, argyrodite), 9 pairwise-disjoint leaves. Checked with ELK and HermiT.
- KG: 5,000 Li/Na materials from Materials Project (≤ 0.15 eV/atom above hull, ≤ 40 sites, 2–5 elements, 527 polymorph groups, 5.6 M triples) + 5,267 extra materials (extended template pool).
- Roles (positive/negative electrode …) and structure families are assigned by **rules** over composition and space group (a known limitation).
- Namespace is pre-release (placeholder).

## 3. K-Ont
- OnT maps concept names into a Poincaré ball (MiniLM-L12 encoder, OnT-galen start); subsumption score s(C,D) = −(d_c(f(C),f(D)) + λ(‖f(D)‖−‖f(C)‖)); existential restrictions via learned role rotations.
- K-Ont keeps the model/objective and adds the ABox: every material/crystal/element is verbalized as a multi-line description (formula, chemical system, DFT properties, space group, lattice, sites) and trained with TBox axioms (oversampled), ABox typing rows (material ⊑ substance) and relation rows (material ⊑ ∃has structure.crystal) with in-batch negatives.
- **Framework retrieval:** one more relation, "has the framework of": a material's *structure-free* description should score highest against KG materials with the same anonymous formula and space group. Learning it alone erased typing (catastrophic forgetting), so a **retention** term keeps embeddings of all KG sentences, 20,000 GALEN concepts and 23 relation/label phrases → one model "K-Ont-52c".

### K-Ont results (1,018 held-out materials)
| Check | K-Ont | without TBox axioms |
|---|---|---|
| Material typing H@1 | 1.000 | 0.641 |
| Crystal typing H@1 | 0.997 | 0.639 |
| Battery role (majority 0.84) | 1.000 | 1.000 |
| Structure family (majority 0.47) | 0.988 | 0.977 |
| Hierarchy (TBox MRR) | 0.969 | 0.313 |
- GALEN benchmark: K-Ont-52c matches OnT on axiom prediction (MRR 0.334–0.339 vs 0.339); loses part of inference ranking (0.014 vs 0.022). Stable across 3 seeds.
- Hard negatives inside K-Ont's own objective: retrieval up, typing collapsed (rejected).
- Other domains: heart disease (303 patients): K-Ont patient embeddings +2.2 AUC over OnT (4/5 classifiers significant). PE-malware ontology (1,000 Windows files): **no gain** over a table of the KG facts (AUC ~0.91–0.95 already); KG training beats the untrained encoder by +0.02–0.03 AUC.

## 4. Crystal structure generation (the main application)

### Template method (works)
For a new composition: candidates = KG materials with the same anonymous formula → ranked by K-Ont similarity + a gradient-boosted ranker over KG facts → top-k frameworks → **element substitution** (elements matched by amount, then electronegativity; cell scaled by atomic radii) → template structures. Combined with CrystaLLM samples and a CHGNet relaxation pick (lowest energy/atom).

Evaluation: 902 held-out KG materials with a known structure (StructureMatcher 0.2/0.3/5°), paired bootstrap 95% CIs.

| Method | found@1 | found@8 |
|---|---|---|
| CrystaLLM (fine-tuned on KG) | 48.3 | 68.3 |
| Composition-rule template | 51.3 | 60.8 |
| Hautier data-mined substitution | 52.1 | 70.1 |
| **K-Ont template** | **60.5** | 71.4 |
| Plain-encoder (no ontology) ranker, same KG relation | 60.5 | 72.7 |
| **3 templates + 5 CrystaLLM** | — | **77.3** (+9.0 [6.9, 11.1] vs 8 CrystaLLM) |
| One answer, CHGNet pick (300-target subset) | CrystaLLM 63.7 | **69.3** (+5.7 [1.3, 9.7]) |
| Ceiling: any of the 8 right | | 79.3 |

- Bigger KG (+5,267 materials): share of targets with a correct candidate 85.6 → 90.9%; found@3/@8 +3.4 each (significant); found@1 unchanged.
- Learning curve: K-Ont start helps only with 5% of training data.
- **Honest caveat:** a plain encoder trained on the same KG relation retrieves templates as well as K-Ont. K-Ont's distinct value = the same model also does ontology reasoning.

### Novel cathodes (no answer key)
199 new compositions (element-substituted known cathodes, charge-balanced with SMACT, not in MP). Adding 3 K-Ont templates to CrystaLLM-large's best of 10: lower CHGNet energy for 34, higher for 0 (−7.5 meV/atom [−11.8, −4.0]). Independent E_hull (teammate) of those 34: template more stable in 32 (1 tie, 1 loss); median 0.025 vs 0.087 eV/atom; 23 vs 13 within 50 meV/atom. Caveat: the 34 were CHGNet-selected, so not an unbiased win rate.

### Attempts to put the knowledge *inside* CrystaLLM (all negative or small)
| Attempt | Result |
|---|---|
| Soft prompt: K-Ont embedding of a retrieved analogue as prefix tokens + gated per-layer adapters, counterfactual training | steers framework (+21 pts retrieved vs random analogue) but **≤ +1.5** accuracy; CrystaLLM: −3.4 vs plain fine-tune |
| Ceiling with the *true* analogue | +2.1 (CrystaLLM), +2.7 (GPT pre-trained from scratch without test compositions) |
| From-scratch GPT (no memorization) + soft prompt | +1.5 [0.5, 2.5], significant but small |
| Hard prompt (template's CIF header: space group, cell) | 45.9% < template itself (60.5%) |
| **Template editor**: CrystaLLM fine-tuned on ~118k (template draft → true CIF) pairs from CrystaLLM's training set (eval compositions removed) | found@1 22.1% (from CrystaLLM-small), 11.4% (from scratch GPT); breaks correct templates (137/479 kept); as extra candidates 75.7% vs 77.1% |
| Learned picker over the 8 candidates (energy, consensus, symmetry, K-Ont score) | 70.5 vs 69.3, not significant; misses are near-ties (< 10 meV/atom under CHGNet) |
| Oxidation-state aware site assignment (bond valence + ionic radii) | no gain: found@1 60.3 vs 60.5; only 556/6,553 placements change, 58 vs 59 right |

**Interpretation so far:** knowledge identifies the framework; the LLM still writes every coordinate, which is where it fails. Knowledge helps most when the retrieved structure is used directly.

## 5. Running now
**K-Ont as a checker of CrystaLLM samples.** For each of CrystaLLM's 8 samples per target, the sample's structure lines (space group, lattice, sites…) are put into the target's KG description and K-Ont scores it against the target's structure-free description (the relation it was trained on). Re-order samples by this score; measure found@1/@3 vs CrystaLLM's own order and the CHGNet pick among K-Ont's top 4 vs all 8. Controls: untrained encoder; "same space group as the K-Ont template" rule.

## 6. Known limitations
- Roles/families are rule-assigned, so near-perfect K-Ont scores partly reflect learning rules.
- Retrieval: K-Ont ≈ plain encoder for template choice.
- Templates cannot create frameworks absent from the KG (~9% of targets have no correct candidate even with the bigger KG); no templates for > 5-element systems (KG has 2–5 elements).
- Selection uses CHGNet with only 40 relaxation steps; MatterSim could not be installed (no Windows wheel, no C++ compiler, no WSL).
- Novel-cathode E_hull check is on a CHGNet-selected subset.
- Planned but not done: numerical feature channel z = [K-Ont vector ; scaled numbers]; competency questions as SPARQL queries; OQuaRE ontology scoring; property prediction (voltage/capacity) from K-Ont embeddings; merging knowledge-track structures into the MatterGen screening funnel; a fair 10k-structure comparison with MatterGen on 31 Li-oxide systems.

## 7. Questions we would like suggestions on
1. Is there a way to make ontology/KG knowledge improve the *generator itself* (not just retrieval) that we have not tried, given that even the true analogue adds < 3 points inside CrystaLLM?
2. How should we position K-Ont's contribution, given a plain encoder retrieves equally well?
3. Which single experiment would most strengthen a conference paper (target: IEEE ICMLA-style)?
4. Is property prediction (voltage, capacity, stability) from K-Ont embeddings a convincing "representation" result, and what baselines should it beat?
5. Any flaws in the evaluation protocol (held-out split by polymorph group, StructureMatcher tolerances, CHGNet pick, bootstrap CIs)?

## 8. Code
GitHub organization: Battery-Cathode-Discovery (repos: battGPT, K-Ont). Key scripts in `K-Ont/abox/`: `kg_condition3.py` (soft prompt), `kg_template_gen.py` (templates), `kg_rerank.py` (ranker), `kg_retriever_ft.py` (framework relation), `kont_framework.py` (retention variants), `kg_pipeline_select.py` (CHGNet pick), `kg_picker.py`, `template_editor.py`, `kg_os_template.py`, `kont_checker.py`; build log in `docs/BUILD_LOG.md`.
