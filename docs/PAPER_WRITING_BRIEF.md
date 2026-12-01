# K-Ont: brief for writing the paper

*Compiled 1 Dec 2026 from the repo as it stands, including uncommitted work up to 30 Nov. Give this file to a new chat first; it points to every source file. All numbers are copied from the result files named in §9.*

---

## 0. What to give the paper chat

1. This file.
2. The current draft `data/paper_kont/kont_paper.tex`, with `refs.bib`, `table_main.tex` and `figs/`. Or upload `data/paper_kont/K-Ont_paper_Overleaf.zip`.
3. `data/expA/paper_tables.md`: every Experiment A number, including the baselines the draft leaves out (see §6).
4. Optional: `docs/KONT_CONTEXT.md` (full project history), `data/expA/report.md` (per-test-set details), and `data/paper_kont/report/K-Ont_results_reading_guide.md` (how to read each chart).

---

## 1. The project in one paragraph

OnT (Yang et al., ISWC 2025) is a language-model ontology encoder that embeds ontology *classes* in a Poincaré ball, so that subsumption becomes geometry. It cannot embed the *individuals* of a knowledge graph.

**K-Ont** extends OnT to individuals, without adding any parameters:
* each individual is written as a short text description;
* its type and relation facts, plus one row per class a reasoner entails for it ("closure rows"), are trained as ordinary OnT rows alongside the ontology's axioms;
* because an individual enters as text, unseen individuals are embedded without retraining.

The work was built on a battery-cathode knowledge graph (battGPT: EMMO/BattINFO-based ontology populated from the Materials Project). It was then tested on OnT's own benchmark extended to individuals, on five KGs, and also used to retrieve crystal-structure templates for new cathode compositions.

* **People:** Team 25 (23CSE498), Amrita Vishwa Vidyapeetham, Coimbatore (Amrita CSE affiliation for all authors). Guide Dr. Gowtham R (CSE), co-guide Dr. M. Ulaganathan (Physics). Team: Akshay KS, R.D. Tarun, S Ajeth, Sarvesha NK, Shantharam P; the K-Ont work is by Shantharam P.
* **Code:** GitHub org `Battery-Cathode-Discovery`, repos `K-Ont` and `battGPT`.

---

## 2. Method, as implemented

* **Encoder.** Starts from `Hui97/OnT-MiniLM-L12-galen` (all-MiniLM-L12-v2, 384-d, Poincaré ball). The architecture and OnT's losses are unchanged:
  * HiT clustering loss (α = 3) and centripetal loss (β = 0.5);
  * existentials as rotations;
  * OnT's conjunction loss for the TBox.
* **Score:** score(x ⊑ y) = −[ d(x, y) + λ(‖y‖ − ‖x‖) ], with λ chosen per model on validation.
* **Verbalisation.** One "Label: value" line per attribute fact. The facts being tested are never included: type lines and target-relation lines are removed. Battery descriptions fit 256 tokens (512 for PE malware).
* **Rows:**
  * type rows (individual ⊑ class, with a sibling and a random negative);
  * relation rows (rotation existentials);
  * in-batch relation negatives (an opt-in OnT patch, `patches/ont_exist_inbatch_negatives.patch`, added because OnT borrowed 96% of relation negatives from class labels);
  * closure rows (one per entailed ancestor);
  * 15% TBox replay.
* **Final recipe** = `kanc` (K-Ont + closure rows). Plain `kont` is the ablation.
* **Experiment A training (fair-comparison protocol):** batch 32, an identical optimiser-step budget for every arm (one pass over steps × 32 rows), seeds 0–2, RTX 4060 laptop (8 GB).

---

## 3. The two drafts

| | `data/paper_v2/kont_ieee.tex` (30 Nov, 09:46) | **`data/paper_kont/kont_paper.tex` (30 Nov, 14:41, newest)** |
|---|---|---|
| Title | *K-Ont: Hyperbolic Embeddings of Ontologies and Their Knowledge-Graph Individuals, with Application to Ontology-Guided Crystal Structure Generation* | *K-Ont: Embedding Knowledge-Graph Individuals in Hyperbolic Ontology Space* |
| Scope | Battery KG + Experiment A + crystal-template generation, in one paper | Experiment A only: the encoder paper |
| Status | Superseded by the newer draft for the encoder story | Complete IEEEtran draft: Intro, Related Work, Background, Method, Setup, Results (7 subsections), Discussion, Conclusion, 7 figures |

The newest draft is a clean encoder paper. The crystal-generation results (§5.5) could be a second paper or an application section; that choice is open.

---

## 4. Main results: Experiment A (the newest draft's core)

**Protocol:** OnT's ranking tasks and filtered MRR (OnT Tables 2–3), applied to individuals.
* **Tasks:** T1 type prediction, T2 relation prediction r(a, ?), T3 type inference (classes that hold only through the hierarchy).
* **Settings:** seen individuals (facts held out), unseen individuals (never trained), and unseen classes (DBpedia).
* **Scale:** 17 test sets, 3 seeds, paired bootstrap (2,000 resamples, 95%).
* **Fairness:** "better" and "worse" always mean significant. Seen-individual inference is excluded, because closure rows state those classes.

**Datasets:**

| KG | Classes | Individuals | Types | Relation facts | Description |
|---|---|---|---|---|---|
| DBpedia | 298 | 17,295 | 17,295 | – | abstract (49 words) |
| WordNet | 74,385 | 7,676 | 8,205 | 3,042 | gloss (16 words) |
| AIFB | 54 | 176 | 167 | 1,503 | publications (41 words) |
| MUTAG | 142 | 340 | 340 | 1,678 | atoms, bonds (50 words) |
| Battery | 23 | 10,000 | 10,000 | 6,211 | chemistry (43 words) |

**K-Ont (kanc) against the best model of each baseline family**, MRR. The bracketed value is K-Ont minus that baseline, with its 95% CI.

| Dataset | Test set | n | K-Ont | OnT family | KG embeddings | GNNs | SBERT zero-shot | **Trained on K-Ont's rows** |
|---|---|---|---|---|---|---|---|---|
| DBpedia | T1 unseen | 3000 | 0.906 | 0.610 OnT (+0.296) | n/a | 0.753 GAT | 0.780 | **0.950 bi-enc (−0.044)** |
| DBpedia | T1 unseen class | 440 | 0.702 | 0.578 | n/a | 0.252 | 0.758 (−0.056) | 0.716 HiT (−0.014) |
| DBpedia | T3 unseen | 3000 | 0.737 | 0.722 OnT-T (+0.015 [0.000, 0.030]) | n/a | 0.023 | 0.181 | 0.808 bi-enc (−0.072) |
| WordNet | T1 seen | 315 | 0.374 | 0.260 | 0.287 RotatE | 0.526 GAT (−0.152) | 0.178 | 0.508 (−0.134) |
| WordNet | T1 unseen | 1365 | 0.503 | 0.355 | n/a | 0.620 (−0.116) | 0.261 | 0.588 (−0.084) |
| WordNet | T2 seen | 578 | 0.557 | 0.342 | 0.161 | 0.499 | 0.351 | 0.751 (−0.195) |
| WordNet | T2 unseen | 594 | 0.623 | 0.399 | n/a | 0.552 | 0.402 | 0.839 (−0.216) |
| WordNet | T3 unseen | 3000 | 0.092 | 0.027 | n/a | 0.020 | 0.004 | 0.181 HiT (−0.089) |
| AIFB | T1 seen | 9 | 0.691 | 0.856 Box2EL-rw (−0.166) | 0.938 ComplEx | 0.946 CompGCN | 0.023 | 0.654 (tie) |
| AIFB | T1 unseen | 53 | 0.893 | 0.893 (tie) | n/a | 0.728 | 0.144 | 0.884 (tie) |
| AIFB | T2 seen | 242 | 0.256 | 0.187 | 0.105 | 0.248 (tie) | 0.258 (tie) | 0.190 (+0.066) |
| AIFB | T2 unseen | 462 | 0.251 | 0.239 (tie) | n/a | 0.224 (tie) | 0.317 (−0.065) | 0.280 (−0.029) |
| AIFB | T3 unseen | 64 | 0.882 | 0.610 (+0.272) | n/a | 0.451 | 0.078 | 0.835 (tie) |
| MUTAG | T2 seen | 241 | 0.330 | 0.346 (tie) | 0.397 RotatE | 0.586 SAGE (−0.256) | 0.198 | 0.434 (−0.104) |
| MUTAG | T2 unseen | 567 | 0.329 | 0.355 (−0.026) | n/a | 0.534 (−0.205) | 0.185 | 0.416 (−0.087) |
| Battery | T2 seen | 1028 | 0.953 | 0.937 (+0.016) | 0.282 TransE | 0.291 | 0.261 | 0.995 (−0.042) |
| Battery | T2 unseen | 1480 | 0.951 | 0.933 (+0.017) | n/a | 0.311 | 0.261 | 0.990 (−0.039) |

**Tally (K-Ont against the best of each family):**

| Family | Wins | Ties | Losses | n/a |
|---|---|---|---|---|
| OnT family (released OnT, OnT-T, Box2EL rewrite) | 12 | 3 | 2 | – |
| KG embeddings (TransE, RotatE, ComplEx) | 4 | 0 | 2 | 11 |
| GNNs (R-GCN, CompGCN, JOIE, GraphSAGE, GAT) | 10 | 2 | 5 | – |
| SBERT zero-shot | 14 | 1 | 2 | – |
| **Trained on K-Ont's rows (HiT recipe, Euclidean bi-encoder)** | **1** | **3** | **13** | – |
| All baselines not trained on K-Ont's rows | 8 | 2 | 7 | – |
| **All baselines** | **0** | **3** | **14** | – |

**Ablations** (from the draft):
* **Descriptions carry the gain.** Feeding K-Ont names instead of descriptions drops it to the rewrite's level (DBpedia unseen typing 0.30, WordNet 0.10). The rewrite fed descriptions gets worse (battery 0.30 vs 0.94 with names).
* **Closure rows.** DBpedia type inference goes 0.40 → 0.74 (OnT-T: 0.72), AIFB 0.58 → 0.88, WordNet 0.04 → 0.09. The cost is direct-type accuracy: WordNet −0.05 to −0.14, DBpedia unseen classes 0.77 → 0.70.

**GALEN is kept.** Prediction MRR with OnT's evaluator: K-Ont 0.308–0.335 vs 0.339 for released OnT, the same cost the other OnT-family arms pay. Inference MRR is low for every model under OnT's unfiltered protocol (0.008–0.030 vs 0.022).

**Geometry test** (same rows, loss, steps, start and dimension; only the space changes; in-batch softmax loss in both arms). Hyperbolic minus Euclidean, out of 17 sets:

| Pair | Wins | Ties | Losses |
|---|---|---|---|
| SBERT start, 384-d | 2 | 10 | 5 |
| OnT start, 384-d | 2 | 11 | 4 |
| SBERT start, 32-d | 4 | 6 | 7 |

Hyperbolic helps hierarchical inference (AIFB T3 unseen +0.11 to +0.14) and low dimensions (DBpedia T3 at 32-d +0.03). It costs on flat relations at low dimension (battery at 32-d −0.10).

**The learned space** (battery KG, held out, against the starting OnT model):
* distance from the origin grows with depth: roots 11.5–11.8 → families/roles 14.3 → leaf families 16.7 → elements 18.5 / materials 18.8 / crystals 19.0 (radius 19.6);
* every subclass axiom puts the child farther out: 16/16 (before training 12/16); Spearman 0.81 (before 0.67);
* own structure family is the nearest of 9 classes 95% of the time by plain distance (before 30%, majority 47%), 98.8% via the learned relation;
* subclass edges rebuilt from distances: MAP 0.94 (before 0.40, random 0.24).

**Battery KG with 1,018 held-out materials** (H@1; MRR for the TBox):

| Model | Material type | Crystal type | Role | Family | TBox MRR |
|---|---|---|---|---|---|
| OnT-galen (start) | 0.000 | 1.000 | 0.67 | 0.30 | 0.28 |
| K-Ont | 1.000 | 0.997 | 1.000 | 0.988 | 0.969 |
| K-Ont without TBox rows | 0.641 | 0.639 | 1.000 | 0.977 | 0.313 |

---

## 5. Other results (not in the newest draft)

### 5.1 Path to the 5,000-material KG (method-validation story)
* **250 materials:** the crystal test was leaking. The sentence named the mp-id, so the untrained baseline scored 98.8%; after the fix it scored 12%. The structure link was not learned (MRR 0.139) until the in-batch negatives fix, after which it was 1.000. Probing showed the model matches formula to unit-cell contents.
* **1,000 materials with polymorphs:** polymorphs cannot be told apart from properties (chance level). Family and role had been copied from label lines (family 100% → 44% once hidden).
* **5,000 materials (K-Ont v2):** all pre-registered pass criteria met (table in §4).

### 5.2 Other domains (K-Ont embedding as a classifier feature)
* **Heart disease (UCI Cleveland, 303 patients, 10 folds):** K-Ont beats OnT as a representation by +2.2 AUC (4 of 5 classifiers significant), and by +4.3 AUC (5/5) when columns are missing. It gives no gain over the complete table (−0.5). An untrained encoder reading the same sentence does about as well.
* **PE malware (1,000 programs):** +0.001 to +0.004 AUC over a table that already scores 0.91–0.95.
* **MUTAG / AIFB as features:** typing unseen individuals, K-Ont 100% / 80.4% vs OnT 39.4% / 0%. As a feature it wins on AIFB (+0.02 to +0.08 AUC) and loses on MUTAG.
* **Lesson:** K-Ont always wins at placing unseen individuals in the ontology. It adds predictive value only when the input lacks the graph's information.

### 5.3 Crystal generation (paper_v2's application half)
* **Templates (K-Ont retrieves a known framework, then elements are substituted), 902 held-out materials, found@1:**
  * K-Ont 60.5%, vs fine-tuned CrystaLLM 48.3%, Hautier data-mined substitution 52.1%, composition rule 51.3%;
  * K-Ont − Hautier = +8.4 [5.5, 11.2] at k = 1; not significant at k ≥ 5;
  * caveat: a plain encoder trained on the same KG relation also reaches 60.5%.
* **One answer per material (300), staged ablation:** CrystaLLM first sample 47.3 → ×8 + CHGNet pick 63.7 → + K-Ont retrieval **69.3** (+5.7 [1.3, 9.7]) → + knowledge tie-break 70.7 (+7.0 [2.3, 11.3] over CrystaLLM ×8 + CHGNet).
* **199 novel cathode compositions:** templates gave a lower energy for 34 and a higher energy for none. An independent E_hull check confirmed 32 of the 34 (median 0.025 vs 0.087 eV/atom). This is a CHGNet-selected subset, not an unbiased sample.
* **30k structure set (v2):**
  * 26,193 CIFs over 31 Li–(Al, Fe, Mn, Ni, V)–O systems, 100% passing bond floors taken from 451 real MP oxides;
  * K-Ont's pick vs a random pick after CHGNet relaxation: +18.9 pts (templates), +29.8 pts (mixed-site);
  * K-Ont proposes + CHGNet picks (top 3 relaxed): stable share 51.7 → 68%;
  * MatterSim S.U.N.: K-Ont 53.5% (14,013) vs OS-conditioned MatterGen 11.9% (3,780).
* **Negative results (knowledge injected inside the language model):**
  * soft prefix / adapters ≤ +1.1, not significant;
  * hard prompt 45.9%;
  * template editor 22.1%;
  * true-analogue ceiling +2.1 to +2.7.

  Lesson: knowledge picks the framework, but the language model still fails at writing the coordinates.

---

## 6. Decision needed before writing: the row-trained baselines

The newest draft's abstract and `table_main.tex` compare K-Ont with **12 baselines** and claim "top model on 10 of the 17 sets". `data/expA/paper_tables.md` and `data/expA/report.md` also contain two more arms trained on **K-Ont's own rows**, which the draft does not show:
* the HiT recipe;
* a Euclidean bi-encoder.

They beat K-Ont on 13 of 17 sets (e.g. DBpedia unseen typing 0.950 vs 0.906; WordNet relation 0.75–0.84 vs 0.56–0.62; battery 0.99 vs 0.95). Including them, the tally is **0 wins / 3 ties / 14 losses**.

The draft's own geometry section trains models on K-Ont's rows with an in-batch softmax loss, and those also outscore K-Ont (DBpedia T1 unseen 0.948 hyperbolic / 0.950 Euclidean vs 0.906). A reviewer who reads the geometry section next to Table main will see the gap.

**What the evidence supports:** the contribution is **the way individuals are turned into training rows** (descriptions, typed and in-batch negatives, closure rows). Every encoder trained on those rows beats every encoder not trained on them, and the "vs OnT family" comparison isolates exactly this (same encoder, checkpoint and steps; only the rows differ). OnT's original losses are not the best way to fit those rows, and the hyperbolic space by itself is not the source of the gain.

Ways to handle it (the authors' choice):
1. **Reframe around the rows.** Present "K-Ont rows" as the method. Report OnT-loss, HiT-loss and bi-encoder variants as instances trained on them, and keep the hyperbolic model for what it uniquely gives: one ontology-faithful ball (§4 geometry), GALEN retention, and hierarchical inference.
2. **Keep the current framing, but add the two arms** to Table main and the tally, and explain in Results/Discussion why the hyperbolic OnT model is still preferred (interpretable ontology geometry, inference wins, a single model for classes and individuals).
3. **Leave them out** only with a clear, stated reason, e.g. that they are ablations of the training objective rather than baselines. Even then, the geometry section exposes the gap, so the text must address it.

Also check: whether `bienc`/`hit` keep GALEN and the hyperbolic structure. Those numbers are not in the result files. Measuring them would make option 1 or 2 decisive.

---

## 7. Limitations already acknowledged in the project (keep them in the paper)

* Battery family and role labels are rule-assigned, so near-perfect battery scores partly reflect the rules.
* AIFB T1 seen has n = 9, so large gaps there are still ties.
* K-Ont needs a text description per individual. Without one it reduces to the nominal rewrite.
* GNNs win where graph structure is the signal (MUTAG; WordNet typing via synset edges).
* Closure rows trade direct-type accuracy for inference.
* GALEN inference MRR is near zero for every model under OnT's unfiltered protocol: the protocol, not a bug.
* Crystal side: templates cannot create frameworks missing from the pool (about 9% of targets). CHGNet relaxation used 40 steps. The novel-cathode E_hull subset was CHGNet-selected.

---

## 8. Safety note on the repo

Most of the newest work is **not committed** (last commit 7 Nov):
* `data/expA/`, `data/paper_kont/`, `data/paper_v2/` and `bench/` are untracked;
* `docs/paper/kont_ieee.tex` is marked deleted;
* `docs/BUILD_LOG.md` is modified.

Commit or back up these folders before more edits.

---

## 9. Source files (all under `Documents/github/K-Ont/`)

| What | Path |
|---|---|
| Newest draft (encoder paper) | `data/paper_kont/kont_paper.tex`, `table_main.tex`, `refs.bib`, `figs/` (arch, main, tally, ablation, geo, disk, depth), `K-Ont_paper.pdf`, `K-Ont_paper_Overleaf.zip` |
| Combined draft (encoder + crystal generation) | `data/paper_v2/kont_ieee.tex`, `K-Ont_IEEE_paper_v2.pdf`, `..._Overleaf.zip` |
| Experiment A numbers | `data/expA/paper_tables.md` (+ `.json`, `paper_table_main.tex`, `paper_table_geo.tex`), `data/expA/report.md`, `summary.json`, `galen.json` |
| Experiment A design and code | `expA/README.md`, `build.py`, `train.py`, `evaluate.py`, `baselines.py`, `galen.py`, `paper_tables.py` |
| Results report and reading guide | `data/paper_kont/report/K-Ont_main_experiments_results.pdf`, `K-Ont_results_reading_guide.md` |
| Full project context | `docs/KONT_CONTEXT.md` (Steps 0–80), `docs/BUILD_LOG.md` (day-by-day; Step 80 = Experiment A) |
| Earlier outline and validation plan | `docs/PAPER_OUTLINE.md`, `docs/VALIDATION_PLAN.md`, `docs/VALIDATION_PLAN_REVIEW.md`, `docs/validation/*.pdf` |
| Hyperbolic-space proof | `abox/hyperbolic_proof.py`, `data/hyperbolic_proof/` |
| Architecture diagrams | `docs/diagrams/*.drawio / .png / .svg` |
| Decks | `deliverables/G025_KOnt_ExperimentA.pptx` |
