# How to read the K-Ont results report

This guide is for `K-Ont_main_experiments_results.pdf`. It explains, page by page, what each chart shows, how to read it, and what you can and cannot claim from it.

---

## 0. Background you need first

### What K-Ont is, in one paragraph
OnT is an existing model. It takes the *names of ontology classes* ("athlete", "darts player") and places them as points inside a curved space called a **Poincaré ball**:
- general classes go near the centre;
- specific classes go near the edge.

OnT **cannot place individuals**: the actual entities, people, molecules or materials in a knowledge graph. **K-Ont** fixes this:
- **Encoding:** each individual is written out as a short text description, then passed through the same encoder as the classes.
- **Training:** the model is trained on the individual's facts (its types and relations), together with the ontology's own rules.
- **Inductive:** because an individual enters as text, a *new* individual can be embedded without retraining.

### The metric: MRR (Mean Reciprocal Rank)
Every test is a **ranking question**. For example: "Here is an unseen DBpedia entity. Rank all 298 classes; where does its true class land?"
- If the true answer is ranked 1st, the score is 1/1 = **1.0**.
- If it is 2nd, the score is 1/2 = **0.5**.
- If it is 10th, the score is 1/10 = **0.1**.

**MRR** is the average of this over all test questions.
- **1.0** = always ranked first.
- **0.5** ≈ typically in the top 2.
- **0.1** ≈ typically around rank 10.

**Filtered** ranking means that other correct answers are not counted against the model. For example, if an entity is both an athlete and an agent, "agent" doesn't push "athlete" down.

> Quick intuition: MRR differences of **0.01–0.03** are small, **0.05–0.15** are clear, and **> 0.2** are large.

### The three tasks (T1, T2, T3)
| Code | Task | Example question |
|---|---|---|
| **T1** | Type prediction | "René Eidams: which class?" → *darts player* |
| **T2** | Relation prediction | "Stefan Decker *is about* ?" → *semantic web* |
| **T3** | Type inference | "René Eidams: which **ancestor** class?" → *athlete*, *agent*. These are never stated, only implied by the hierarchy. This is the test that needs the ontology. |

### The three settings
| Setting | Meaning |
|---|---|
| **seen** | The individual was in training, but this particular fact was hidden. |
| **unseen** | The individual was **never** in training. This tests whether the model generalises to new data. |
| **unseen class** | (DBpedia only) The class had **no** training individual at all. |

### The five datasets
| Dataset | What the individuals are | Why it's in the test |
|---|---|---|
| **DBpedia** | 17k Wikipedia entities, 298 classes | Rich text descriptions and a deep hierarchy |
| **WordNet** | 7.7k nouns, 74k classes | A very large ontology, with part-of relations |
| **AIFB** | 176 researchers | A small standard RDF benchmark, with several relations |
| **MUTAG** | 340 molecules | Structure-heavy; graph models are expected to be strong here |
| **Battery** | 10k materials/crystals | Our own domain KG |

Altogether this gives **17 test sets**. Seen-individual inference is excluded, because K-Ont's ancestor rows state those answers during training, which would be unfair.

### "Better / tie / worse": how significance works
Each comparison uses a **paired bootstrap**:
- the same test questions are used for both models;
- they are resampled 2,000 times;
- this gives a 95% interval for the difference.

| Interval | Verdict |
|---|---|
| Entirely above 0 | **better** (green) |
| Entirely below 0 | **worse** (red) |
| Crosses 0 | **tie** (grey); the difference could be noise |

This is why a set with a small number of questions can show a large gap that is still a tie. For example, AIFB seen typing has only 9 questions.

---

## Page 1 — Summary tiles and scorecard

### The eight tiles
| Tile | How to read it |
|---|---|
| **12 / 3 / 2** | Out of 17 sets: K-Ont is better than the *best* OnT-family model on 12, tied on 3 and worse on 2 |
| **10 / 2 / 5** | The same comparison against the best of five graph neural networks |
| **10 of 17** | On 10 sets K-Ont has the highest score of all 13 models. The runner-up tops only 3. |
| **3 of 3** | Type inference on unseen individuals: K-Ont wins on every dataset that has this test |
| **17 of 17** | K-Ont can answer every test set. TransE, RotatE, ComplEx, R-GCN, CompGCN and JOIE can answer only 6, because they cannot embed new individuals. |
| **0.31–0.34** | After learning a KG, K-Ont still scores about the same as the original OnT (0.339) on OnT's own GALEN benchmark |
| **16 / 16** | In the ball, every child class sits farther from the centre than its parent |
| **95%** | Held-out crystals land closest to their own structure-family class |

### The scorecard
One row per category, with a verdict:
- **strong / passed**: K-Ont clearly does what it claims.
- **mixed**: the result depends on the situation; read the section for details.
- **reported**: losses that are stated openly.

---

## Section 1 — OnT's benchmark on individuals

### The heatmap (the big table of coloured squares)
- **Rows** are the 14 models (K-Ont, K-Ont without closure rows, and 12 baselines), grouped by family. K-Ont (final) is the top row, in red.
- **Columns** are the 17 test sets: dataset, then task, then setting.
- **Cell colour:** darker red means a higher MRR.
- **Boxed cell** is the best score in that column.
- **n/a** means the model *cannot* answer that set at all. These are per-name models facing unseen individuals.

**How to read it.** Scan the K-Ont row and compare it with each column's darkest cell. Notice:
- **Grey rows full of n/a** (TransE, RotatE, ComplEx, R-GCN, CompGCN, JOIE): these models are blind to new individuals.
- **K-Ont vs the OnT rows:** K-Ont is darker almost everywhere. OnT released, for example, scores 0.02 on AIFB typing, against 0.69–0.89 for K-Ont.

### The dot plot (one row per test set)
- **Big red dot:** K-Ont.
- **Other markers:** the best model of each family:
  - ◆ OnT family;
  - ■ graph networks;
  - ▲ KG embeddings;
  - ● SBERT.
- **Grey bar:** the spread from the worst to the best marker in that row.
- **Right margin:** K-Ont minus the best baseline.
  - ▲ green = significantly better.
  - ▼ red = significantly worse.
  - ● grey = tie.

**How to read it.** A red dot at the right end of its row means K-Ont is leading. The right-hand column gives the verdict at a glance.

### Key numbers to remember
- **Unseen DBpedia entities:** 0.91, vs 0.61 for released OnT.
- **Unseen classes:** 0.70 vs 0.58.
- **Type inference on unseen individuals:**
  - DBpedia 0.74 vs 0.72;
  - AIFB **0.88 vs 0.61**;
  - WordNet 0.09 vs 0.03.

WordNet inference is low for every model, because there are 74,000 candidate classes.

---

## Section 2 — Against each baseline family

### Left chart: win/tie/loss bars
Each bar covers the 17 sets, split into:
- green: K-Ont better;
- grey: tie;
- red: K-Ont worse;
- hatched: no model in that family can answer the set.

| Bar | What it says |
|---|---|
| OnT family (3) | K-Ont's own family. This is the most important comparison, with 12 wins. |
| GNNs (5) | Graph models: 10 wins, 5 losses. The losses are on structure-heavy data. |
| KG embeddings (3) | 11 of the 17 sets are hatched (not answerable); among the rest, 4 wins and 2 losses |
| SBERT zero-shot | 14 wins: training clearly matters |
| All 12 baselines | Against the best of *all* of them, per set |

### Right chart: coverage
How many of the 17 sets each model can answer. The six per-name models stop at **6**. This is a structural limitation, not a tuning issue: they store one vector per training entity and have nothing for a new one.

### Where K-Ont loses, and why
- **MUTAG (molecules):** the signal is in the bond graph. GraphSAGE uses the graph directly (0.53–0.59 vs 0.33).
- **AIFB seen typing:** only 9 questions; CompGCN scores 0.95.
- **WordNet typing:** GAT uses synset edges that an unseen noun still has (0.62 vs 0.50).

---

## Section 3 — Ablations

The chart has one bar group per test set, with four bars:
1. **Grey:** OnT + Box2EL rewrite, using names. This is the standard way to put individuals into OnT.
2. **Light pink:** K-Ont queried with **names only**.
3. **Pink:** K-Ont with **descriptions**, without ancestor (closure) rows.
4. **Red:** the final K-Ont, with **closure rows**.

**How to read it:**
- **Bar 2 vs bar 3** shows what the *description* contributes. With names only, K-Ont collapses to the baseline's level (DBpedia 0.30), so **the text is the signal**.
- **Bar 3 vs bar 4** shows what *closure rows* contribute. The inference groups jump: DBpedia 0.40 → **0.74**, AIFB 0.58 → **0.88**. There is a small cost on direct types (WordNet −0.05).
- **Error bars** show the spread across the 3 seeds. AIFB has large bars because it is tiny (64 questions).

---

## Section 4 — Ontology kept (GALEN)

GALEN is the medical ontology OnT was originally trained and published on. The question is whether learning a KG makes the model forget GALEN.

- **Left panel:** GALEN *prediction* MRR, with one bar group per KG trained on.
  - The dashed line is released OnT (0.339).
  - All the OnT variants sit slightly below it (0.31–0.34), K-Ont included.
- **Right panel:** GALEN *inference* MRR. It is tiny for **every** model (≈0.01–0.03), because OnT's evaluator is unfiltered. This is a protocol effect, not a failure.

**Takeaway:** K-Ont pays the same small cost as any OnT variant retrained on a new ontology; it doesn't forget GALEN.

---

## Section 5 — Hyperbolic vs flat space

**The experiment:** the model is trained twice, with identical data, loss, steps, start checkpoint and size; the only change is the space (curved vs flat). This was done for three pairs:
- 🔵 SBERT start, 384 dimensions;
- 🔴 OnT start, 384 dimensions;
- 🟠 SBERT start, 32 dimensions.

**The chart:** one row per test set.
- **Each dot** is the hyperbolic score minus the Euclidean score.
- **Each line** is the 95% interval.
- **Filled dot** = significant; **hollow dot** = tie.
- **Right of the black zero line** means hyperbolic is better.

**How to read it:**
- Most dots are hollow and close to zero, so on most tasks **geometry makes no difference**.
- **AIFB inference:** all three pairs are far right (+0.11 to +0.14). For hierarchical reasoning, curved space helps.
- **DBpedia inference at 32 dimensions:** +0.03. With few dimensions, curved space packs a deep hierarchy better.
- **Battery at 32 dimensions:** far left (−0.10). For flat relations in a small space, curved space hurts.

**Honest claim:** hyperbolic geometry helps *hierarchy* and *compactness*, exactly as theory predicts. It is not a universal win.

---

## Section 6 — The hyperbolic space follows the ontology

### Poincaré maps (two discs)
- **Distance from the centre** is the exact hyperbolic distance. The rings are at 12, 14, 16 and 18; the rim is at 20.
- **Angles** are fitted so that points that are close in the model are close on the page. This is a 2-D illustration of a 384-dimensional space.
- **Left:** before training. Everything is one clump, and classes and individuals are mixed.
- **Right:** K-Ont.
  - Classes (diamonds) sit inside.
  - Individuals sit at the rim.
  - Cathodes (red) and anodes (teal) are on separate arcs.
  - Each structure family (one colour each) has its own sector.

### Depth chart (box plots)
Distance from the centre for each ontology level, shown before (grey) and after (red):
- after training, the levels step outwards: roots < families < leaf families < individuals;
- before training, they don't.

### Before/after scores (dumbbell chart)
Each row is one structural test. The grey dot is before training, the red dot is K-Ont, and **further right is better**.

| Test | Meaning |
|---|---|
| Subclass axioms 16/16 | Every child class is farther out than its parent |
| Depth vs radius 0.81 | Deeper classes sit farther out (rank correlation) |
| Own family nearest 95% | A held-out crystal is closest to its correct family class |
| 10 nearest share family 95% | Neighbours in the ball are similar crystals |
| Edges rebuilt, MAP 0.94 | The ontology's subclass links can be recovered from distances alone |
| Path vs distance 0.83 | Graph distance in the ontology matches ball distance |

---

## Section 7 — Battery KG checks

Three bar colours:
- grey: the starting OnT;
- pink: K-Ont trained **without** the ontology's rules (axioms);
- red: full K-Ont.

| Group | Read it as |
|---|---|
| Material / crystal typing | Can an unseen material be classed correctly? K-Ont 100% / 99.7%. Without axioms, 64%. |
| Role / family, label removed | Can it infer cathode/anode role and structure family from chemistry alone? 100% / 98.8%. The dotted line marks the majority-class baseline (84% / 47%). |
| Ontology rules (TBox MRR) | Does it still know the class hierarchy? 0.97. Without axioms, **0.31**. |

**Key insight:** remove the axioms and typing collapses, while roles and families survive, because those come from relation facts. **The ontology is what gives K-Ont its reasoning.**

**Caveat:** role and family labels come from rules over chemistry, so the near-perfect scores partly mean "learned the rules".

---

## Section 8 — Other domains

### Left: unseen-individual typing
Can the model place a brand-new patient, molecule or researcher under its correct class?
- K-Ont: 100% (heart), 100% (MUTAG), 80% (AIFB).
- OnT: 0%, 39%, 0%. OnT can't read the individual, so it puts it under the wrong class.

### Right: heart disease with columns missing
Bars show the AUC gain from adding K-Ont's embedding to the patient table when some columns are hidden.
- **All bars are positive**, so K-Ont brings back information the table lost.
- The gains are larger with 3 columns hidden.

### Bottom: classifier AUC
This uses the embedding alone as input to 5 standard classifiers.
- **AUC** is the area under the ROC curve: 0.5 is chance and 1.0 is perfect.
- Grey is an untrained encoder, dark slate is OnT, red is K-Ont.
- The results are **mixed**:
  - K-Ont beats OnT on heart and AIFB;
  - it loses on MUTAG and malware;
  - an untrained encoder reading the same text is often as good.

**Honest reading:** K-Ont's job is placing individuals in the ontology, which it always wins. Using it as a generic feature for a downstream classifier helps only when the classifier's input is missing what the graph knows.

---

## Cheat sheet: what you can safely claim

✅ **Safe to say**
- K-Ont beats every OnT-family model on 12 of 17 sets, ties 3 and loses 2.
- It's the top model on 10 of 17 sets.
- It's the only ontology model that handles unseen individuals on every set.
- It wins type inference for unseen individuals on all three datasets that have it.
- It keeps OnT's GALEN performance (0.31–0.34 vs 0.339).
- Its hyperbolic space is organised by the ontology (16/16 axioms, MAP 0.94).
- Ablations show that descriptions and closure rows are both necessary.

⚠️ **Say with qualification**
- "Hyperbolic space helps": only for hierarchical inference and low dimensions.
- "Better than graph networks": on 10 of 17 sets, not on structure-heavy data such as MUTAG.
- "Useful as features": only when the downstream input lacks the graph's information.

❌ **Don't say**
- "K-Ont beats every baseline everywhere." GNNs win on MUTAG and on some WordNet typing sets.
- "Hyperbolic is always better."

---

## Likely questions, with short answers

**Q: Why is WordNet inference so low (0.09)?**
There are 74,000 candidate classes and the training rows are seen less than once. Every model is low there; K-Ont is still 3× the best baseline.

**Q: Why exclude seen-individual inference?**
Closure rows state those ancestor classes during training, so the answers would be partly memorised. Excluding the set keeps the comparison fair.

**Q: Are the numbers from one lucky run?**
No. Each number is a mean over 3 seeds, and every win or loss is checked with a paired bootstrap.

**Q: Why is GALEN inference so small for everyone?**
OnT's own evaluator is unfiltered and includes the query concept among its candidates, which pushes scores down for every model.

---

## Glossary
| Term | Meaning |
|---|---|
| **TBox** | The ontology's rules: classes, subclass links, relation axioms |
| **ABox** | The facts about individuals: types and relations |
| **Individual** | A concrete entity, such as a person, molecule or material |
| **Poincaré ball** | A curved (hyperbolic) space; room grows exponentially towards the edge, which suits trees |
| **Closure rows** | Extra training rows stating every ancestor class that a reasoner entails |
| **Box2EL rewrite** | The standard trick of turning a fact about an individual into a class axiom ({a} ⊑ C), named by its label |
| **Per-name model** | Stores one vector per training entity, so it can't handle new ones |
| **Inductive** | Can embed new, unseen individuals without retraining |
| **MRR / H@10** | Ranking scores; H@10 is the share of questions with the true answer in the top 10 |
| **AUC** | Classifier quality: 0.5 is chance and 1.0 is perfect |
| **Paired bootstrap** | A significance test that resamples the same questions for both models |
