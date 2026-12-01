# Reviewer assessment and expanded validation programme

Date: 19 November 2026. Companion to VALIDATION_PLAN.md; the original plan is unchanged.
This document proposes experiments. It does not claim they have been executed, independently reproduced, or passed.

## 1. Claims and priorities

Validation should distinguish (a) implementation correctness, (b) predictive performance and generalisation,
(c) attribution to the proposed component, and (d) physical usefulness. No finite experiment proves correctness
in every domain. A component need not beat every baseline on every metric to be useful.

Priorities: P0 = required before relying on a headline claim; P1 = necessary for the corresponding strong claim;
P2 = useful extension or robustness analysis. Freeze tests and decision rules before new runs.

The existing plan covers the main stages but mixes diagnostics with decisive evidence, assumes some winners,
and marks broad claims Done based on narrower historical evidence. An immutable experiment manifest should
identify dataset snapshots, splits, input fields, teacher/retention sets, model and role checkpoints, candidate pool,
feature transforms, seed, screening settings and code commit for every reported result.

### Corrections to the existing plan

- Block 3's claim "any domain, better than other hyperbolic models" is not an appropriate acceptance criterion.
  Evaluate a specified set of domains and tasks and report limitations. Separate typing, relations, hierarchy,
  inference and downstream classification.
- Schema consistency and successful loading do not demonstrate full populated-KG consistency. Verify the ontology,
  imports, reasoner profile and ABox scope in each saved reasoner report. ELK covers the supported EL fragment.
- Rebuilding the same data demonstrates reproducibility, not source correctness. Current versus historical MP data
  may change; audit against a frozen source snapshot.
- Full/no-geometry descriptions are information ablations, not paraphrase robustness tests.
- Public WordNet class hierarchy tests do not by themselves test unseen KG individuals or attribute-rich descriptions.
- Three seeds for 52c do not establish seed stability of the base encoder, minimal retriever or complete generator.
- A true type stated in "Type:" can make typing trivial. An untrained baseline helps, but field removal and
  label-free inputs are needed for an inference-from-facts claim.
- Step 77 reports discrimination of uncovered queries, not complete confidence calibration or an evaluated routing policy.
- A fixed number of released structures per system is not balanced formula coverage or an exhaustive enumerator test.
- A 92.5% pass rate on reference oxides only estimates rejection of those references. It does not measure detection
  of invalid structures, and reference data used to select cutoffs must be separated from calibration test data.
- MLFF agreement is not a substitute for DFT agreement. Both models can share systematic errors.
- Phonons and finite-temperature AIMD answer different questions. Short AIMD survival does not prove harmonic
  dynamical stability; small imaginary modes require numerical-convergence analysis.
- Equal released sample counts do not equalise hidden proposal/filtering work. Uniqueness depends on sample size.
- "Three seeds or bootstrap" is not interchangeable: seeds measure run variation; bootstrap addresses sampling
  uncertainty under its assumptions. Pair tests only on shared targets. Cluster by formula/system/prototype as needed.
- Do not require the winner in advance. Specify an endpoint and a practically meaningful effect or noninferiority
  margin, then report the estimate and interval, including negative results.

## 2. P0 audit findings from the inspected implementation

### Retention exposure

abox/kg_retriever_ft.py builds its retention corpus using list(full.values()) and the complete material/crystal
verbalisation files, without an explicit training-ID filter in that block. Intersect those exact files with held-out
IDs. If held-out examples are present, gradients expose the model to their descriptions, even without explicit
retrieval labels. Report that version as transductive/unlabelled-test exposure rather than strict inductive testing.
Run a train-only retention comparison before claiming strictly unseen-individual generalisation for that variant.
This finding does not establish contamination of the minimal no-retention release model.

### Reranker split

abox/kg_rerank.py cross-fits the learned boosted ranker over targets held out from the earlier encoder. Each
out-of-fold prediction is useful evidence, but these targets are not untouched by all downstream development.
Split by formula/polymorph group, fit PCA and other learned transforms inside folds, and reserve a final test set
unused for feature choice, threshold choice, model selection or routing calibration. Audit candidate-pool membership
separately: a test target must not re-enter via the extended pool or an equivalent duplicate.

## 3. Block-by-block experiments

### B1. Ontology and populated KG

Claim: formal constraints are satisfied and represented facts faithfully match their recorded sources.

- P0: Run schema consistency, named-class satisfiability and applicable populated-KG consistency checks on the
  exact released versions. Add controlled contradiction fixtures, such as an individual explicitly assigned to
  disjoint classes. Verify detection; do not expect every wrong fact to cause inconsistency under open-world semantics.
- P0: Run shape/constraint checks for required fields, units, datatype ranges, referential integrity and provenance.
  Distinguish completeness checks from OWL entailment.
- P1: Stratify a source audit across entity types, predicates, units, common/rare classes and derived labels.
  Independently compare against frozen MP records. Report factual and unit errors separately with intervals.
- P1: Execute all competency queries with expected answer sets on hand-checked and realistic fixtures. Report
  precision/recall where questions return multiple results.
- P1: Re-run population for determinism and idempotency, and inject missing/malformed source records to test
  retry/fail behaviour. Preserve schema/import and source-snapshot identifiers.

### B2. Verbaliser, row builder and split construction

Claim: the model receives the intended facts and supervision without answer or split leakage.

- P0: Round-trip every feasible structured field; separately audit deliberate omission, rounding, units, missingness
  and tokenizer truncation. Report coverage at the field level, not just sentence-level success.
- P0: Build an exposure ledger across KG rows, negatives, teacher/retention data, scaler fitting, retrieved candidates,
  extension pools and feature transforms. Check IDs, reduced formulas, polymorph groups and structural duplicates.
- P0: Use label/ID-free descriptions for typing and relation tests. Compare type/name-only, facts-only, shuffled-label
  and full-input controls to identify answer copying.
- P1: Audit negatives against all known valid targets and ontology ancestors. Text inequality is insufficient when
  several materials share a true family/role; missing facts are not automatically false.
- P1: Test unit-equivalent formatting, field order, paraphrases and controlled missing fields on fixed examples.
  Keep information removal separate from equivalent reformulation.

### B3. Encoder mechanics and objective implementation

Claim: calculations match the intended objectives before assessing benchmark superiority.

- P0: On a tiny hand-specified hierarchy, independently calculate distances, depth scores, relation transformations,
  sampled-negative losses and target ranks. Check score direction, ties, zero-loss cases and gradient finiteness.
- P0: Check that valid training steps reduce the intended toy constraint violations. Confirm negative-sampler exclusions
  and loss weights. Confirm changing a relation affects the relation score.
- P1: Check model save/reload and batched/unbatched embeddings within tolerance, finite manifold distances and
  documented ball-domain assumptions. Verify role checkpoint pairing and ordinary encoding versus training mode.
- P1: Compare gradient-checkpointed and ordinary execution on small fixed batches with controlled randomness.

### B4. General K-Ont representation quality

Claim: ontology-and-instance training improves specified tasks beyond text shortcuts and simpler objectives.

- P0: On label-free held-out individuals, report macro/micro typing, hierarchical precision/recall, MRR and leaf/sibling
  confusion. Include majority, random, frozen OnT and a comparably trained flat/text classifier baseline.
- P1: Test held-out multi-target relations, all known positives, hard sibling targets and relation direction. Report
  filtered and raw ranks where appropriate; permutation/shuffled-label controls establish reliance on supervision.
- P1: Compare inferred ancestors, disjointness violations and multi-hop entailment against reasoner-derived answers
  excluded from training. Depth ordering alone is not logical completeness or soundness.
- P1: Use public domains with genuine instances and descriptions; document label provenance. Add unseen-instance
  and unseen-instance-class settings with the class-name/schema exposure made explicit.
- P1: Matched-budget ablations: no TBox, no extra instance negatives, Euclidean/flat objective, no relation training,
  and retention when used. Compare seed distributions and report task-specific trade-offs.
- P2: Vary curvature, dimension and ontology mixture. Check collapse/hubness, description robustness and performance
  under missing attributes. Projection plots are illustrations, not evidence of high-dimensional geometry by themselves.

### B5. Framework retrieval and any learned reranker

Claim: rank useful frameworks for structure-free queries with a frozen candidate pool and appropriate generalisation.

- P0: Test frozen encoder, retrieval-tuned OnT, retrieval-tuned K-Ont, composition rule, Hautier and random ranking
  on the same candidates and construction budget. Train/tune all learned components without final test exposure.
- P0: Report same-space-group prediction separately from anonymous structural-framework matching and substituted
  reference-structure recovery. Same SG is the current training proxy, not a definition of the same topology.
- P1: Factor the combined ranker: prompt-only, KG-only, retriever-only, combinations, with/without hull and pool-popularity
  features. Fit learned transforms within folds. Match inputs when attributing gains to ontology pretraining.
- P1: Report end-to-end success on all targets, candidate availability, structural pool ceiling, and ranking success
  conditional on a usable template existing. Do not silently discard no-candidate targets.
- P1: Test formula-group, prototype-held-out and chemical-system/element-combination-held-out splits as distinct claims.
  Never claim independence from foundation-model pretraining exposure if it cannot be established.
- P1: Calibrate abstention using validation data: coverage-risk curves, error/detection precision-recall and the actual
  accepted-query accuracy. Evaluate any route-to-MatterGen policy against always-route and never-route controls.

### B6. Formula enumerator and template/host pool

Claim: valid intended formulas are generated within the declared search space, and pool coverage is understood.

- P0: Exhaustively compare a small bounded enumeration with an independent brute-force implementation. Test reduced
  formula equivalence, charge feasibility, integer counts, size bounds, exclusion rules and unsupported chemistry.
- P1: Separate existence of an allowed oxidation-state assignment from physically plausible oxidation states and from
  experimental synthesizability. Audit mixed-valence assumptions and noninteger intermediate charge heuristics.
- P1: Compare selected versus eligible formula distributions, including no-template formulas. Measure which prior
  filtering and quota choices drive apparent yield or novelty.
- P1: Freeze a common pool for ranker comparisons. Measure pool size/extension effects independently, including
  duplicate entries and contamination. Report candidate-host stability filters explicitly.

### B7. Substitution, HNF supercells and metal ordering

Claim: the builders construct the intended periodic structures and search metal assignments correctly.

- P0: Identity substitution must reproduce the input structure up to matching tolerance. Relabelling and serialization
  must preserve intended composition, periodicity and site provenance. Count atom conservation before/after each step.
- P0: For simple HNF fixtures verify integer matrices, determinant = multiplicity, volume/atom scaling, periodic
  distances and equivalence of representations. Test impossible counts and supercell size limits.
- P0: Independently compare q^T F q with direct pymatgen Ewald energies for neutral test charge assignments. Verify
  invariance to site permutation and that accepted greedy swaps reduce the declared objective.
- P1: Enumerate all orderings for tractable small cells. Measure the heuristic's gap to the exact Ewald optimum,
  unique-ordering coverage and sensitivity to starts/cell shapes. Ewald optimum is not a DFT ground state.
- P1: Compare Ewald, random and alternative charge/placement rules using the same host/ordering budget and later
  MLFF/DFT outcomes. For equal-charge metals Ewald may be unable to distinguish chemically different orderings.
- P1: Isolate builder backtests using an oracle host to separate construction failure from retrieval failure; also
  report the full retrieval-plus-construction recovery rate.

### B8. Geometry/bond-floor acceptance

Claim: the filter removes problematic starts without excessive false rejection.

- P0: Use independent known-good references plus controlled bad structures (collisions, compressed cells, bad
  stoichiometry), with periodic-neighbour checks and self-image contacts for small cells.
- P1: Estimate false rejection on unseen real structures and detection on distinct invalidity types. Use independent
  labels or physical outcomes rather than defining invalidity by the tested cutoff itself.
- P1: Compare no filter, original clash rule, bond floors and stretches under identical relaxer budgets. Report raw
  proposals, repair rate, rejections, downstream convergence, stability and cost.
- P1: Validate stretch and distance thresholds on development data, freeze them, then test. Evaluate self-consistent
  physical outcomes after repair; a passing distance threshold does not imply a valid bonded framework.

### B9. Relaxation, energy, novelty and uniqueness

Claim: the common evaluator computes physically meaningful and comparable results.

- P0: Retain per-structure IDs, model versions, raw/final CIFs, energies and units, forces/stress, convergence,
  iteration count, failures and reference-hull version. Verify CIF-energy alignment and a traceable funnel.
- P0: Independent fixtures for energy-per-atom conversion, corrected reference energies, known phase mixtures,
  hull distance and stability thresholds. Do not double-apply corrections; document below-reference-hull treatment.
- P1: Evaluate CHGNet and MatterSim on the same starting structures, then DFT on a declared sample. Report errors,
  stable-call precision/recall, relaxation failures and calibration by generator, complexity and template distance.
- P1: Compare common-geometry single points as well as independently relaxed endpoints to distinguish energy-model
  bias from different relaxation minima. Two models agreeing does not certify accuracy.
- P0: Validate novelty/uniqueness with reordered sites, primitive/supercells, translations, small distortions and known
  matches. Separate composition novelty, species-sensitive structural novelty and anonymous prototype novelty.
- P1: Fix duplicate representatives deterministically; assess matching tolerances and ordered/disordered references.
  Recompute uniqueness-versus-sample-budget curves. Report final as well as initial space-group/prototype distributions.

### B10. DFT and physical stability

Claim: physical confirmation supports the declared screened-candidate or whole-pipeline success rate.

- P0: Validate pseudopotentials, functional/U values, magnetic starting configurations, k-point/cutoff convergence,
  forces/stress and correction compatibility with the hull. Cross-code comparison needs compatible reference phases
  or a justified recalculated hull; QE energies cannot simply be subtracted from unrelated VASP references.
- P1: Use the same DFT protocol and declared sampling rules for both pipelines. Screened-SUN samples estimate
  confirmation among screened survivors. Include stratified below/near/above-threshold samples to estimate MLFF errors.
- P1: Prespecify uncertainty/power or a sequential precision target. 50+50 is a pilot, not a guaranteed adequate
  superiority study. Report every attempted calculation, failures and exclusions.
- P1: Track changes of symmetry, framework, volume and candidate ordering under DFT. Recompute novelty/uniqueness
  and hull values on final structures. Confirmation at 0.03 and at 0.1 eV/atom are different endpoints.
- P2: Converged phonon tests for shortlisted structures; interpret finite-size/numerical imaginary modes. AIMD at
  relevant temperatures is complementary. Synthesis/XRD supports experimental claims, not all candidates by inference.

### B11. Battery relevance

Claim: selected materials have useful cathode behaviour, beyond generic crystal stability.

- P1 for cathode-performance claims: verify charge accounting and theoretical capacity units; compare voltage curves
  and delithiation energies on known cathodes with the same functional/reference choices.
- P1: For matched shortlisted candidates assess accessible Li extraction, phase changes/decomposition, average and
  step voltages and volume change. Theoretical complete Li removal is not demonstrated reversible capacity.
- P2: Li migration barriers/connectivity, electronic transport and oxygen-release risks as relevant to the intended claim.
  Reserve cycling, rate capability, practical capacity and synthesis claims for corresponding experimental evidence.

### B12. End-to-end comparison and attribution

Claim: a precisely defined K-Ont pipeline endpoint exceeds the selected MatterGen baseline under declared resources.

- P0: Define two tasks separately: fixed-formula CSP (same requested formulas) and chemical-system discovery (same
  elements and conditions). Do not use exact-formula control against a system-only baseline to claim intrinsic superiority.
- P0: Audit the existing common-MatterSim comparison from the raw runs and exact sun_summary.py, not only transcribed
  totals. Track all construction/filtering attempts, failure counts, input sizes and pre-release deduplication on both sides.
- P1: Match allowed atom counts, conditioning information and target weighting. Report success-versus-proposal count,
  expensive evaluator calls and wall-clock/GPU hours. Resampling released sets controls sample-size effects only.
- P1: Factorial attribution: same formulas/pool/builders with random, composition, Hautier, frozen-encoder,
  retrieval-tuned OnT and retrieval-tuned K-Ont selectors; apply the same physical evaluator. Cross relevant selectors
  with no energy selection versus a fixed energy-selection budget. Separate direct and host-based construction.
- P1: Report structural recovery for CSP and discovery yield for novel queries separately. Discovery endpoints include
  near-hull SUN, stricter hull thresholds, prototype novelty, coverage/diversity and cost. Report the existing on/below-hull
  endpoint even when its ordering favours MatterGen.
- P1: Obtain DFT-confirmed novel/unique yield under matched sampling. A conditional survivor-confirmation rate is not
  a whole-generator yield; combine correctly with screening counts and selection probabilities when estimating yield.
- P1: Repeat stochastic generation/training where applicable. Use paired formula comparisons on common formulas,
  stratified/unpaired comparisons on different collections, and clustered intervals for shared formula/prototype/system.
- P1 only for an integration-benefit claim: compare MatterGen alone, K-Ont proposal + unchanged MatterGen,
  adapter augmentation alone and both interventions. Hold data quantity/training/generation budget fixed or disclose
  changes. Keep a final test outside K-Ont screening, adapter training and all selection decisions.

## 4. Practical execution order

1. P0 exposure/status audit, objective fixtures and evaluator/hull checks. Correct claims or fix protocols first.
2. One locked general-encoder benchmark with label-free inputs, matched simple baselines and repeated seeds.
3. One locked retrieval benchmark with same-SG and actual structure labels, train-only transforms and pool ceilings.
4. Small builder/filter fixtures plus held-out reference and exact-ordering tests.
5. Reuse existing candidates for selector ablations and common-MLFF screening, with raw/final funnel counts.
6. A power/precision-planned DFT pilot, then the matched confirmation study. Separate energetic and battery claims.
7. Robustness/OOD and integration studies only to support those additional claims.

Do not run every possible ablation merely to increase experiment count. Every experiment should connect a specific
failure mode to a decision or a defensible claim. A null result narrows the claim rather than invalidating all other blocks.

## 5. Sources

- Local: VALIDATION_PLAN.md, BUILD_LOG.md, abox/kg_retriever_ft.py, abox/kg_rerank.py,
  OnT/ont/losses/logical_loss.py, bench/mattersim_sun_compare.py and bench/qe_inputs.py (inspected 19 Nov 2026).
- MatterGen official evaluation guidance: https://github.com/microsoft/mattergen#evaluation . It distinguishes
  MLFF evaluation from the publication's DFT comparisons and provides detailed per-structure outputs.
- Szymanski & Bartel (2025), Establishing baselines for generative discovery of inorganic crystals,
  DOI https://doi.org/10.1039/D5MH00010F . Motivates strong prototype/ion-exchange baselines and separate
  consideration of stability, structural novelty and property targeting.
