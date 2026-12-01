# K-Ont crystal generation: session summary (to 13 Nov 2026)

What was built, what was found, how K-Ont is compared with the MatterGen pipeline, and what is still open.
Every number is from our own runs (docs/BUILD_LOG.md, Steps 69–76) or, where marked, from the team's MatterGen paper
draft (main_v2.pdf). Stability figures are machine-learned force fields, not DFT, unless stated.

> **Do not commit this file.** It quotes the teammate's unpublished MatterGen results and the paper draft. Same rule as
> `KONT_CONTEXT.md`, the decks and `PROJECT_CONTEXT.md`.

---

## 1. Where things stand

| Area | Status |
|---|---|
| K-Ont template generation (method) | **Complete**: retrieval, one-to-one templates, host-based (mixed-site) templates, bond check, CHGNet selection |
| 26,193-structure release (31 Li-oxide systems) | **Done**, unrelaxed; zip sent to the teammate (`data/gen30k/release_zips/G025_gen30k_all.zip`, 23 MB) |
| Audit and strengthening (Steps 69–72) | **Done**, logged |
| K-Ont vs OnT on four datasets (Step 73) | **Done**, logged |
| Preliminary comparison with MatterGen (Step 74) | **Done**, logged; DFT still decides it |
| Full-release CHGNet screening (Step 75) | **Stopped by you**; partial results saved, bug fixed, resumable |
| DFT | **Teammate runs MatterSim + DFT on our CIFs** (same pipeline as for his structures); Param Rudra access possible later |
| Decks and figures | Four decks, two sets of architecture diagrams; see section 6 |
| Commits | **Nothing from Steps 69–76 is committed** |

---

## 2. Development log (Steps 69–76)

### Step 69: audit of what K-Ont's ranking contributes to the 30k set
Question: K-Ont only *ranks* real frameworks. Does that ranking pick better structures than random or a rule?
Method: several candidate frameworks per formula relaxed with CHGNet (400 template + 300 mixed-site formulas, 4,835
structures, 3.6 h GPU), energy above the Materials Project hull from 2,566 entries (`abox/gen30k_audit.py`, outputs in `data/gen30k/audit/`).

| Stable (E_hull ≤ 0.1 eV/atom) | One-to-one templates | Host-based (mixed-site) |
|---|---|---|
| K-Ont first pick | **51.8%** | **83.3%** |
| Random pick | 43.3% | 79.3% |
| Lowest template E_hull | 41.0% | 72.0% |

K-Ont's pick relaxes lower than a random pick: +18.9 [10.0, 27.5] (templates), +29.8 [19.3, 39.8] (mixed), wins minus
losses. Weak points that remain: rank does not predict bond validity (~50% pass at every rank); K-Ont decides nothing
for the 60% of mixed formulas with three hosts or fewer; template structures drop a median 144 meV/atom on relaxation.
An early 52-formula run pointed the other way (−12 [−38, +12]); it was too small.

### Step 70: K-Ont proposes, CHGNet picks
Same table, no new relaxations (`abox/gen30k_rerank.py`). Share stable, 400 template formulas:

| Selection | Stable |
|---|---|
| Random | 43.2% |
| K-Ont first pick | 51.7% |
| Boosted trees on K-Ont score, hull, stretch, size | 56.8% |
| One CHGNet single point per candidate, lowest kept | 63.2% |
| … then relax the top 3, keep lowest | **68.0%** |
| Ceiling of the candidate pool | 69.5% |

Mixed-site: 83.3% → 87.3% (trees) → 88–89% (top 3 relaxed); ceiling 89.3%.

### Step 71: CrystaLLM-large as a second proposer (test not met)
`abox/gen30k_large.py`, 5 samples per formula, 120 template + 20 mixed formulas.
- Bond-check pass: 20.5% (small model: 2%); valid and distinct 10.7%; mixed-site cells 7%, 97 s per sample.
- Stable: CrystaLLM-large alone 21.7% vs K-Ont first pick 48.3%; K-Ont top 3 60.8% → with CrystaLLM 63.3%
  (+2.5 [0.0, 5.8]); fixed test not met. On known materials it still adds +7.6 (61.7% → 69.3%).
- Decision: architecture unchanged (K-Ont proposes, CrystaLLM optional, CHGNet picks); CrystaLLM off for the 30k
  multi-metal Li oxides.
- Caveat: only 5 samples per formula (the literature often uses ~20); its figure is a low estimate.

### Step 72: retriever fine-tuned on relaxed energies
`abox/gen30k_ft.py`, 5-fold cross-validation by formula. First pick, templates: 51.7% → 55.5% from the K-Ont
retriever (+3.8 [0.0, 7.5], fixed test narrowly missed), 60.8% from plain OnT (+9.0 [5.5, 12.8]). The gain is from the
energy labels, not from K-Ont's earlier training. A CHGNet single point (63.2%) is still at least as good.

### Step 73: K-Ont vs OnT on two public RDF benchmarks (MUTAG, AIFB)
`bench/kont_rdf.py`; data from the R-GCN benchmark repository (1.2 MB, downloaded with your approval; not committed).

| | MUTAG (340 compounds) | AIFB (176 researchers) |
|---|---|---|
| Unseen individual typed under its class | **K-Ont 100%** vs OnT 39.4% | **K-Ont 80.4%** vs OnT 0% |
| As classifier feature (AUC), K-Ont − OnT | −0.01 to −0.07 (OnT better; 2 of 5 significant) | +0.02 to +0.08 (4 of 5 significant) |

Neither beats an untrained encoder on the same sentence. Across battGPT, heart, MUTAG and AIFB: K-Ont always wins at
placing unseen individuals in the ontology; as a classifier feature it wins on heart and AIFB, loses on MUTAG and on
PE malware; GALEN: equal on prediction, lower on inference. This is the honest claim: **a clear winner at what it is
built for, not a universally better feature vector.**

### Step 74: preliminary comparison with OS-conditioned MatterGen
See section 4.

### Step 75: screening the release, DFT inputs
- `bench/screen_release.py`: candidates = formulas not in Materials Project (286 dropped) with redox capacity
  (9,899 formulas, 23,504 structures). Stages: CHGNet single point → relax the lowest per formula → relax two more
  for formulas near the cut → select (stable ≤ 0.1, novel vs Alex-MP-20, one per formula, bond-valence states,
  DFT set).
- **Bug found and fixed:** after a GPU out-of-memory error at structure 2,368, 21,136 single-point energies failed
  silently, so only 823 formulas reached relaxation. Fix: smaller batches, free GPU memory after an error, retry
  failures.
- **Stopped by you** after the fix, with the rerun just started (32 of 21,136). Saved in `data/gen30k/screen/`:
  823 formulas relaxed, 850 extra relaxations, 2,368 valid single points. Rerun resumes and redoes only what is
  missing. Time estimate if resumed: ~7–8 h at 2.5 s per relaxation (as measured in the comparison run) or
  ~18–20 h at 7 s (as in the broken run). These are estimates.
- `bench/qe_inputs.py`: Quantum ESPRESSO inputs with the draft's Table 2 settings (PBE+U with MP U values, GBRV,
  45/360 Ry, Marzari–Vanderbilt 0.02 Ry, vc-relax BFGS, ferromagnetic high-spin start from bond-valence states) and a
  Slurm array script. Tested on two structures. Needs the teammate to confirm the pseudopotential file names and the
  k-point convention. Now optional, since the teammate runs DFT with his own pipeline.

### Step 76: MatterGen's own reference set
`bench/mattergen_reference.py`. Downloaded `reference_MP2020correction.gz` from the MatterGen repository (873 MB,
SHA-256 verified; read through a restricted unpickler that refuses classes and functions). Extracted the 3,398
Li–Al–Fe–Mn–Ni–V–O entries (2,472 Materials Project, 926 Alexandria). Its MP2020-corrected energies equal our MP
entries (median difference 0.0). Used for the hull (same as the draft) and for novelty (StructureMatcher against
Materials Project and Alexandria entries of the same formula).

---

## 3. Other work in the session

- **Architecture questions answered:** mixed-site and host substitution are the *same module* (`abox/gen30k_mixed.py`);
  host substitution is the one-metal case. The deck now calls them two kinds of template: one-to-one and host-based
  (mixed-site).
- **69.3% vs 68.0% explained:** different tests. 69.3% = share of 300 *known* materials whose one answer matches the
  real structure. 68.0% = share of 400 *new* formulas whose answer is stable. Within each test: known materials
  K-Ont + CHGNet 61.7% → with CrystaLLM 69.3% (+7.6); new formulas K-Ont top 3 60.8% → with CrystaLLM 63.3%
  (+2.5, not significant). **Correction recorded:** I had said CrystaLLM adds +5.7 to K-Ont; +5.7 is what K-Ont adds
  to CrystaLLM (63.7% → 69.3%).
- **OnT without training:** inference-only OnT works (the "before" model), but organises a new ontology only loosely
  (12/16 axioms ordered, MAP 0.40 vs K-Ont 16/16, 0.94).
- **Samples per formula for CrystaLLM-large:** 5 is our choice for budget, not a standard; ~20 is common.
- **MatterSim:** no Windows build; WSL is not installed (needs administrator rights and a reboot, which you must do).
  Time estimates only: 1M model ~2–4 s per relaxation, 5M model 2–3× slower.

---

## 4. The comparison with MatterGen: idea and result

### 4.1 Framing (agreed)
Two **complete pipelines** compared on what each produced, not "K-Ont is better than MatterGen".

| Class | Metrics | How to state |
|---|---|---|
| **Directly comparable** (same method or plain counts) | oxidation-state validity (same BVAnalyzer); coverage per system and per element count; stability trend with complexity; cost per candidate; novelty (same reference) | state differences |
| **Indicative** (different evaluators) | stable share, median E_hull | claim a winner only for a large gap |
| **Not comparable yet** | DFT stability, final candidates | needs DFT on both |

Suggested sentence: *"Both pipelines were applied to the same 31 Li–(Al, Fe, Mn, Ni, V)–O systems. Each was evaluated with
its own relaxation (MatterGen: MatterSim; K-Ont: CHGNet) on the same reference hull (Alex-MP-20); oxidation-state
validity was assessed with the same bond-valence method for both."*

Rules agreed in the discussion:
- A random 1,240-structure sample is acceptable for **rates** (about ±2.6 points on a ~30% rate); a hand-picked
  sample is not. The sample is stratified (40 per system), seeded and recorded.
- Compare rates (share passing each stage), not counts: 26,193 vs 15,980 structures.
- "If K-Ont doesn't win, stop" is the wrong rule. Stop only if K-Ont is clearly worse on stability, coverage,
  validity and cost at once.
- The fairest final test: the same person runs both sets through the same MatterSim, hull, novelty and DFT. The
  teammate agreed to run MatterSim and DFT on our structures "like he did for his". Conditions to keep it fair:
  1. same funnel and settings as his paper, with the count at every stage;
  2. oxidation-state step: report **both** "single valence only" and "any assignable", since ours has no target;
  3. uniqueness: one per formula for ours (one per formula–oxidation-state pair for his), stated;
  4. DFT on a **random** sample of ~150–360 of our S.U.N. set (a comparable rate to his 122 of 361), top
     candidates added separately and labelled;
  5. compare rates.

### 4.2 Preliminary result (Step 74)
K-Ont: 1,239 structures (40 per system at random), CHGNet relaxation, E_hull on **MatterGen's own hull**, novelty
against the same reference. MatterGen: 15,980 conditioned structures from the draft. Remaining difference: CHGNet vs
MatterSim.

| Measure | K-Ont | MatterGen | Reading |
|---|---|---|---|
| Median E_hull (eV/atom) | **0.089** [0.087, 0.093] | 0.129 | K-Ont lower |
| Within 0.1 eV/atom | **59.3%** [56.6, 62.0] | 28.4% [27.7, 29.1] | K-Ont about 2× |
| Within 0.05 eV/atom | **11.8%** | 4.2% | K-Ont about 3× |
| Within 0.1, by elements 3/4/5/6/7 | **63 / 73 / 58 / 38 / 25%** | 45 / 36 / 27 / 13 / 3% | K-Ont ahead at every size |
| Novel among stable | 94.1% | 92.4% | about equal |
| Stable and novel per structure | **55.9%** | 18.8% (also needs the target OS) | K-Ont ahead |
| Single / mixed / not assignable (BVS) | 42.3 / 53.4 / **4.4**% | **63.0** / 16.3 / 20.7% (unconditioned pool) | MatterGen better on single valence |

Other numbers: by source, host-based 62.3% ≤ 0.1, one-to-one 46.4%, host substitution 80.0%. With an MP-only hull
instead: median 0.084, 66.5% (the Alexandria phases raise E_hull by 5.5 meV/atom on average). Six of MatterGen's ten
ranked formulas are in our release; K-Ont's best CHGNet E_hull for them is 0.043–0.103 (5 of 6 ≤ 0.1); theirs are DFT
values (−0.005 to 0.023), so not comparable yet.

### 4.3 Is "K-Ont is better" justified?
- **On stability: probably yes, not proven.** The median gap (0.04 eV/atom) is about the size by which universal force
  fields can disagree, so CHGNet vs MatterSim may explain part of it. DFT on random samples of both sets settles it.
- **Reason to expect it:** every K-Ont structure starts from a real, low-energy framework; MatterGen builds from scratch.
- **Where MatterGen is better:** it can invent frameworks no database holds (K-Ont reuses 1,089 known ones), and it
  controls oxidation state (K-Ont's formulas allow mixed valence, so 53% of its structures are mixed-valence).
- **By the stop rule:** K-Ont wins on stability and coverage, loses on valence, so continuing is justified.

### 4.4 Funnels to put side by side
| Stage | MatterGen (draft) | K-Ont |
|---|---|---|
| Generated | 15,980 (799 pairs × 20) | 26,193 (10,675 formulas) |
| Stable (force field ≤ 0.1, + OS match) | 3,256 | CHGNet on MatterGen's hull (+ BVS both ways) |
| Novel | 3,009 (92%) | vs Alex-MP-20 |
| Unique, one per formula | 362 | one per formula |
| DFT ≤ 0.03 eV/atom | 122 of 361 (34%) | teammate's DFT on a random sample |
Report S.U.N. per generated structure (theirs 2.3%), per formula attempted (46%), and the novel share of stable (92%).

---

## 5. Open items and next steps

1. **Teammate runs MatterSim + DFT on the 26,193 CIFs**, following the five fairness conditions in 4.1. Ask which
   MatterSim model (1M or 5M) he used.
2. **Optional:** resume the CHGNet screening (cross-check of MatterSim vs CHGNet, and a DFT set from our side). Say the
   word; it resumes where it stopped.
3. **Param Rudra access:** if granted, a first DFT batch can be built from the formulas screened so far (random order, so
   an unbiased sample); inputs are ready (`bench/qe_inputs.py`, to be confirmed with the teammate).
4. **Housekeeping:** Steps 73–76 into `KONT_CONTEXT.md` and the decks; commit scripts and `BUILD_LOG.md` only when
   you say so.
5. **Research gaps for the paper:** DFT confirmation of the comparison; head-to-head significance; genuinely new
   frameworks (not possible with templates).
6. **Decide:** restructure the technical deck to ~20 slides (two figures as the architecture slides, charts instead of
   tables, code references in an appendix). Not started.

---

## 6. Decks, figures and files produced

| File | What |
|---|---|
| `docs/G025_KOnt_CrystalGen_Guide.pptx` | 32 slides, guide review; template / Hautier / mixed-site worked examples; speaker notes |
| `docs/G025_KOnt_Technical_Deep_Dive.pptx` | 38 slides; **superseded** |
| `docs/G025_KOnt_Technical_Review.pptx` | 43 slides, formal style; no code on content slides, code-reference slide per part |
| `docs/G025_KOnt_Complete.pptx`, `G025_KOnt_Presentation.pptx` | complete (86+) and compact decks, updated to Steps 69–72 |
| `docs/diagrams/G025_KOnt_Architecture.{drawio,svg,png}` | block-style K-Ont architecture |
| `docs/diagrams/G025_KOnt_Template_Generation_Blocks.{drawio,svg,png}` | block-style template generation |
| `docs/diagrams/paper/Fig_KOnt_*.{pdf,svg,png}` | journal-style figures (180 mm, 600 dpi) |
| `docs/diagrams/make_block_diagrams.py`, `make_paper_figures.py`, `diagram_lib.py` | edit these and re-run to regenerate |
| `bench/kont_rdf.py` | MUTAG / AIFB comparison |
| `bench/compare_mattergen.py`, `mattergen_reference.py` | comparison with MatterGen; reference set |
| `bench/screen_release.py`, `qe_inputs.py` | screening; Quantum ESPRESSO inputs |
| `abox/gen30k_audit.py`, `gen30k_rerank.py`, `gen30k_large.py`, `gen30k_ft.py`, `kont_output_example.py`, `hyperbolic_galen_ref.py` | Steps 69–72 and outputs |
| `data/gen30k/release_zips/G025_gen30k_all.zip` | the 26,193 CIFs sent to the teammate |

Style preference recorded: architecture diagrams as clean block diagrams (short title + one line per box, dashed lanes,
right-angle arrows); paper figures with minimal text, icons and equations; decks formal, self-explanatory, code on
separate reference slides.

---

## 7. Standing rules

- Never print or commit the Materials Project key (in `battGPT/.env`); never open other projects' `.env`.
- Ask before downloads (name, source, size). Done this session for MUTAG/AIFB (1.2 MB) and MatterGen's reference
  (873 MB).
- Do not touch the teammate's `~/mattergen`. Keep his unpublished results, the paper draft and Li₃Mn₂NiO₆ out of the
  public repo; `data/gen30k`, `data/mutag`, `data/aifb`, `data/mattergen_ref` must never be committed.
- Read downloaded pickles only through `abox/safe_pickle.py` (or a restricted unpickler).
- One GPU job at a time; no CPU pools alongside GPU training; at most 3 CPU workers.
- No co-author line in commits (user instruction overrides the default); ask before committing.
- Update `KONT_CONTEXT.md`, the decks and `BUILD_LOG.md` after each experiment.

## 8. Caveats to carry into any write-up

- CHGNet vs MatterSim is the one remaining evaluator difference in the preliminary comparison; DFT is the final judge.
- A hull limited to Materials Project lowers E_hull relative to Alex-MP-20 (5.5 meV/atom on average); the comparison
  uses the Alex-MP-20 hull.
- MatterGen's counts come from the draft (summary statistics only), so no paired test is possible on the preliminary
  data.
- The released CIFs are unrelaxed starting structures; all reuse known frameworks.
- Family and role labels in the battery graph are rule-assigned.
