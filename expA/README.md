# Experiment A: OnT's own benchmark, extended to individuals

**Question.** OnT proves itself by ranking held-out subclass facts (prediction) and facts a reasoner derives
(inference), scored by its own subsumption score. K-Ont claims to do the same for *individuals*. A runs OnT's
tasks and metrics on individuals, under identical training, against OnT as published and against OnT with the
ABox converted the way OnT's paper points to (Box2EL's rewrite).

**Hypothesis.** Encoding an individual by its description, trained with K-Ont's rows, places it correctly in
the ontology:
- at least as well as the Box2EL rewrite for seen individuals;
- clearly better for unseen ones, where the rewrite has only a name;
- without losing OnT's own GALEN performance.

## Models

All three models start from `Hui97/OnT-MiniLM-L12-galen` and share:
- the batch size (32), learning rate and TBox replay (15%);
- the exact number of optimiser steps: one pass over steps × 32 rows, so the learning-rate schedule is identical;
- seeds 0, 1 and 2.

| Model | How individuals enter |
|---|---|
| `ont` | Not at all: OnT trained on the dataset's TBox only |
| `bx` | Box2EL rewrite: `C(a)` → `{a} ⊑ C`, `r(a,b)` → `{a} ⊑ ∃r.{b}`, with `{a}` named by its label. Rows are written by OnT's own `prepare_ontology_data` rules: nf1 and nf3 rows with random negatives, plus exist rows |
| `kont` | K-Ont: the same rewrite with `{a}` = the description; type rows with a sibling and a random negative; relation facts as rotation exist rows; in-batch exist negatives |
| `ont0` | Evaluated only: the released OnT checkpoint |

## Tasks

All tasks are ranked by the model's own score and filtered, as in OnT's Tables 2–3. The metrics are MRR,
Hits@1, Hits@10 and mean rank.

- **T1 type prediction:** candidates are all classes.
- **T2 relation prediction:** `r(a, ?)`; candidates are every target of `r`. Each model gets the better of OnT's
  rotation and "r some B" text scorers, chosen on validation.
- **T3 type inference:** classes that hold only through the hierarchy, never stated.
- **T4 GALEN:** OnT's prediction and inference benchmarks with OnT's evaluator (`galen.py`).

**Settings:**
- *seen*: trained individuals, with these facts held out (T1/T2) or never stated (T3);
- *unseen*: the individual never appeared in training;
- *unseen classes* (DBpedia only): no training individual of that class at all.

**Fairness rules.**
- A description never contains a test target: types and target relations are removed from it.
- Training facts that point to non-training individuals are dropped.
- The centripetal weight λ is chosen per model on validation individuals.
- Every model is scored with both names and descriptions, and both are reported.

## Data (`data/expA/<ds>/graph.json`, built by `build.py`)

| Dataset | Individuals | Facts |
|---|---|---|
| DBpedia | 17k abstracts, 298 classes | Types |
| WordNet | 7.7k instance nouns, 74k classes | Types, part-of (instance → instance) |
| AIFB | 176 persons | Position types, is-about topics, works-at-project |
| MUTAG | 340 compounds | Has-structure, where the target is a structure class |
| Battery | 5k materials + 5k crystals | Has-structure (material → crystal), electrode role, structure family |

## Run

```
bash expA/queue.sh > data/expA/logs/queue.log 2>&1   # 45 trainings, then evaluation, GALEN, report
```

Each step can also be run on its own:

```
.venv/Scripts/python.exe expA/build.py --dataset all
.venv/Scripts/python.exe expA/train.py --dataset aifb --arm kont --seed 0
.venv/Scripts/python.exe expA/evaluate.py --dataset aifb
.venv/Scripts/python.exe expA/galen.py
.venv/Scripts/python.exe expA/report.py   # -> data/expA/report.md, summary.json
```

## Follow-up: ancestor rows (`kanc`)

DBpedia type inference was K-Ont's one clear gap (0.40 against 0.72 for OnT trained on the TBox only).
`kanc` = K-Ont plus one training row per entailed ancestor class of each training individual, with the same
step budget and 3 seeds.

```
bash expA/followup_anc.sh > data/expA/logs/followup_anc.log 2>&1
```

Results on unseen individuals:
- **Type inference:** 0.737, vs 0.722 for TBox-trained OnT (+0.015 [0.000, 0.030]).
- **Cost:** direct-type prediction drops 0.927 → 0.906, and unseen classes 0.768 → 0.702.

Only the unseen settings count as inference here: for seen individuals, this arm is trained on the very classes it is asked to infer.

Part 2 (`expA/followup_anc_all.sh`) ran `kanc` on the other four datasets.

**Decision: `kanc` is the final K-Ont recipe; plain `kont` is the ablation.**

| | Wins | Ties | Losses |
|---|---|---|---|
| `kanc` | 12 | 3 | 2 |
| `kont` | 11 | 4 | 2 |

These count the 17 test sets against the strongest baseline. `kanc` wins inference on every dataset and costs some
direct-type accuracy.

Slides: `python expA/make_slides.py` writes `deliverables/G025_KOnt_ExperimentA.pptx`.
