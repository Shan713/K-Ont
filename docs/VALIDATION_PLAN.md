# K-Ont: validation and correctness experiments, block by block

Written as a reviewer would ask for them. Each block must be shown correct on its own, then the end-to-end claim
("K-Ont produces better crystals than MatterGen") is tested with every block fixed.

Status: **Done** = in BUILD_LOG (step number) · **Partial** = run, but something is missing · **Needed** = not run yet

Pipeline blocks (as in the report's architecture):
1. Knowledge graph (battgpt:kg)
2. Verbaliser and training rows
3. K-Ont encoder (general correctness, any domain)
4. Framework retrieval / ranker
5. Formula enumerator and candidate pool
6. Structure builder (one-to-one, host-based)
7. Bond-floor / geometry check
8. Electrochemical analysis
9. End to end: K-Ont pipeline vs MatterGen

(MLFF relaxation / S.U.N. screening and DFT validation are out of scope for this plan.)

---

## Block 1: Knowledge graph

Claim: the KG is logically consistent and its facts match the source data.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 1.1 | Reasoner consistency (ELK + HermiT) on TBox and TBox+ABox | no unsatisfiable classes, consistent | Done (Steps 11–12) |
| 1.2 | Rebuild from scratch on a second machine | identical material data | Done (Step 18) |
| 1.3 | Fact accuracy audit: 200 random triples checked against Materials Project | ≥ 99% correct | Needed |
| 1.4 | Coverage: share of ontology terms MP can fill that the KG actually fills | report; gaps explained | Partial (Step 24) |
| 1.5 | Competency questions answered by SPARQL vs ground truth | all answered correctly | Partial (listed in the architecture, not reported as a table) |

## Block 2: Verbaliser and training rows

Claim: the sentences say what the KG says, and do not leak the answer being tested.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 2.1 | Leakage audit: the tested label (structure family, role) never appears in a held-out sentence | 0 leaks | Done (Steps 16, 23) |
| 2.2 | Faithfulness: parse facts back out of 200 sentences and compare with the KG | ≥ 99% recovered | Needed |
| 2.3 | Verbalisation robustness: two templates or paraphrases give the same results | difference within seed noise | Partial (two variants, Step 8) |
| 2.4 | Row checks: no row whose negative equals its own child or parent | 0 such rows | Done (Steps 12–13) |
| 2.5 | Train/test split audit: no held-out material, or a polymorph of one, in training rows | 0 overlaps | Done (Step 17, polymorph groups Step 22) |

## Block 3: K-Ont encoder (general correctness)

Claim: K-Ont places classes and unseen individuals correctly in hyperbolic space, in any domain, better than other hyperbolic models.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 3.1 | Held-out typing of unseen individuals (battery KG) | above OnT and the start model | Done (Steps 17, 36) |
| 3.2 | Hyperbolic geometry: depth, order (child farther out), branch, kNN purity, graph MAP, Poincaré maps | K-Ont > OnT on each | Done (Step 62) |
| 3.3 | **Wide-variety datasets vs hyperbolic baselines** (DBpedia, 9→70→219 classes, mixed domain; WordNet, 74k classes) vs Poincaré embeddings, OnT, HiT released and TBox-trained | K-Ont ≥ best baseline on typing, order, consistency; 95% intervals | Partial (paused; DBpedia K-Ont seeds 0–1 trained) |
| 3.4 | Unseen-class individuals (DBpedia classes with no training individuals) | well above chance; level-1 near seen-class level | Partial (paused) |
| 3.5 | Other domains: heart, MUTAG, AIFB, PE malware | report honestly (malware: no gain) | Done (Steps 57b, 73) |
| 3.6 | Keeps the original ontology skills: GALEN axiom prediction and inference | within a few points of OnT | Done (Steps 49, 52) |
| 3.7 | Ablations: no TBox, no in-batch negatives, no geometry, no retention loss | each part shown to matter | Done (Steps 19, 21, 43, 54) |
| 3.8 | Seed stability: 3 seeds, mean ± sd | sd small vs effect | Done (Step 55); also part of 3.3 |
| 3.9 | Logical consistency of predictions: predicted leaf, its parent and its top class agree | > baselines | Partial (in 3.3) |
| 3.10 | Sensitivity to curvature / dimension and to paraphrased sentences | stable | Needed |

## Block 4: Framework retrieval / ranker

Claim: for a new formula, K-Ont ranks the right known crystal framework near the top, better than standard methods.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 4.1 | Held-out found@1/3/8 vs Hautier substitution, composition similarity, fine-tuned CrystaLLM (902 held-out) | K-Ont best (60.5 vs 52.1 / 51.3 / 48.3 at k=1) | Done (Steps 41, 47) |
| 4.2 | Significance: paired bootstrap / McNemar for 4.1 | 95% interval excludes 0 | Partial (check the interval is reported for every row) |
| 4.3 | Per-family and per-element-count breakdown | no family where K-Ont collapses | Needed |
| 4.4 | Leakage control: test frameworks never seen with the same composition | audit passes | Partial (polymorph split; needs explicit statement) |
| 4.5 | "Framework not in pool" flag: calibration (precision/recall) | report | Done (Step 77) |
| 4.6 | Ablation in retrieval: K-Ont vs random ranker vs untrained encoder | K-Ont > both | Done (Steps 42, 69) |

## Block 5: Formula enumerator and candidate pool

Claim: the target formulas are chemically valid and new.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 5.1 | Charge balance with common oxidation states | 100% | Done (P1, Step 63) |
| 5.2 | Novelty of formulas vs MP (and ICSD if available) | report share already known | Partial (MP done; ICSD needed) |
| 5.3 | Coverage: formulas per system, element-count spread | balanced | Done (970 per system, Step 68) |

## Block 6: Structure builder

Claim: the builder turns a framework plus a formula into a sensible crystal, and can rebuild known ones.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 6.1 | Backtest: rebuild held-out known compounds; StructureMatcher match rate | above random ordering | Done (host-based Ewald found@1 15.2 vs 6.4 random, Step 65) |
| 6.2 | Backtest of the one-to-one mode alone | report match rate | Partial (Steps 41, 44) |
| 6.3 | Sanity: composition exactly as targeted, sensible density, no overlapping atoms | 100% | Done (P5/P7 checks, Step 66) |
| 6.4 | Duplicates inside the set (StructureMatcher) | report; remove | Done (uniqueness in S.U.N.) |
| 6.5 | Oxidation-state-aware placement ablation | report | Done (no gain, Steps 47, 59) |

## Block 7: Bond-floor / geometry check

Claim: the filter removes unphysical structures and keeps real ones.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 7.1 | Calibration on real MP Li-M-O oxides: pass rate of known-real structures | about 92.5%, so few false rejects | Done (Step 67) |
| 7.2 | Old 0.5 Å check shown too lax | documented | Done (Step 67) |
| 7.3 | Threshold sensitivity (5/10/15% stretch) vs later S.U.N. rate | chosen threshold justified | Needed |
| 7.4 | Bond-valence sum check as an independent filter | report agreement | Partial (bvs_ok in Step 78) |

## Block 8: Electrochemical analysis

Claim: the voltage and capacity numbers are right.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 8.1 | Method check on known cathodes (LiCoO2, LiFePO4, LiMn2O4): computed voltage vs experiment / MP | within ~0.3 V | Needed |
| 8.2 | Voltage and capacity for the S.U.N. candidates from both generators | report distributions | Needed |

## Block 9: End to end, K-Ont vs MatterGen

Claim: on the same 31 Li-oxide systems, the K-Ont pipeline gives more stable, unique and novel crystals than MatterGen.

| # | Experiment | Pass criterion | Status |
|---|---|---|---|
| 9.1 | Same systems, same relax + hull, S.U.N. rate per generated structure | K-Ont 53.5% vs MatterGen 11.9% | Done (Step 78) |
| 9.2 | Equal budget: subsample both to the same number per system, bootstrap intervals | gap holds | Needed |
| 9.3 | **Structural novelty**: a reviewer will say templates reuse known frameworks. Count prototypes (structure types) not in MP for both generators | report honestly; K-Ont novelty is compositional, MatterGen's can be structural | Needed |
| 9.4 | Diversity: distinct formulas (10,675 vs 3,933), distinct prototypes, system coverage | report | Partial (formulas done) |
| 9.5 | On-target rate (all requested elements present) | K-Ont 100% vs MatterGen 58.7% | Done (Step 78) |
| 9.6 | Ground-state discovery: structures on or below the hull | report honestly: MatterGen 204 vs K-Ont 11 | Done (Step 78), must be stated |
| 9.7 | **K-Ont's own contribution**: whole pipeline with K-Ont ranker replaced by random / Hautier / composition ranker, same S.U.N. screen | K-Ont ranker > replacements | Partial (Steps 69–70 on CHGNet; repeat with MatterSim S.U.N.) |
| 9.8 | Integrated K-Ont → MatterGen (K-Ont conditions MatterGen) vs MatterGen alone | improvement shown | Needed (architecture drawn, Step 78) |
| 9.9 | Cost: GPU-hours per S.U.N. structure | report | Needed |

## Cross-cutting (every block)

- 3 seeds or bootstrap 95% intervals on every headline number; paired tests between methods.
- A leakage audit per split (KG → rows → retrieval → generation), written in one place.
- Negative results kept in the paper (malware, CrystaLLM injection, hard negatives).
- Reproducibility: commit hash, configs and commands per table; public code; data release, with the teammate's unpublished results excluded.

## What a reviewer will push on hardest (priority order)

1. 9.3: structural novelty. Template-based results look strong partly because the frameworks are already known to be stable.
2. 9.7: isolating K-Ont's contribution inside the full pipeline (vs Hautier / random ranker).
3. 3.3: K-Ont correctness on public, mixed data vs hyperbolic baselines (paused; about 3 GPU-hours left).
4. 9.2: equal-budget comparison with intervals.
5. 9.6: stating openly that MatterGen finds more structures on or below the hull.
