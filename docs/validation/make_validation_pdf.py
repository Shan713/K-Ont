"""K-Ont validation and correctness experiments, block by block -> PDF (HTML printed by headless Chrome).

Numbers are taken from docs/BUILD_LOG.md (step numbers given per row) and data/gen30k/mattersim_sun/summary.json.

    .venv\\Scripts\\python docs\\validation\\make_validation_pdf.py
    -> docs/validation/G025_KOnt_Validation_Experiments.pdf (+ .html)
"""
import html
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# block: (title, claim, [ (id, experiment, why / what it proves, output, status) ])
BLOCKS = [
    ("Knowledge graph (battgpt:kg)",
     "The graph is logically consistent, its facts match the source data, and it can be rebuilt.",
     [
         ("1.1", "Reasoner check of the battGPT ontology (ELK, EL profile; HermiT, OWL 2 DL)",
          "Proves logical consistency: no contradictory or unsatisfiable classes, so everything K-Ont learns from the TBox is sound.",
          "Ontology v0.3.2: 894 triples, 32 classes, 28 object / 30 datatype properties; consistent under ELK and HermiT; the 9 structure-family leaves are pairwise disjoint.",
          "Done (ontology build)"),
         ("1.2", "Built-in validation stage of the population pipeline (required links, positive lattice values, provenance, re-read)",
          "Proves completeness: no empty or placeholder facts reach K-Ont.",
          "5,000-material KG, 5.6 M triples, validation passed. The first build was invalid (DNS outage, 52 empty cells); the check caught it, and the pipeline was changed to retry-or-stop and rebuilt.",
          "Done (Part 3)"),
         ("1.3", "Rebuild of the 250-material KG from scratch on a second machine",
          "Proves reproducibility: the same code and inputs give the same graph.",
          "Identical 250 material IDs; materials 250, crystals 250, sites 4,744, bonds 19,942, property nodes 2,118 all equal; triples 325,031 vs 325,138 (difference traced and explained).",
          "Done (Step 18)"),
         ("1.4", "Ontology coverage: terms Materials Project can fill vs terms actually written",
          "Proves coverage: the graph uses the ontology fully where data exists.",
          "71 of 91 terms used, then 79 of 91 after fixing 8 missing ones (oxidation states, SMACT validity, crystal-system link, property subclasses, live electrode data). The rest need lab data or are abstract parents.",
          "Done (Step 24)"),
         ("1.5", "Manual spot check against Materials Project (LiFePO4 mp-19017; 5-material Protégé demo with faculty checklist)",
          "Proves factual correctness on hand-checked examples.",
          "LiFePO4 worked example: band gap 3.92 eV, formation energy -2.48 eV/atom, Pnma, 28 sites, Li+ Fe2+ P5+ O2-, olivine, positive electrode. 5-material demo graph (70,323 triples, 0 validation errors) opened in Protégé with a faculty-verification checklist.",
          "Done"),
         ("1.6", "Random audit of 200 triples against Materials Project",
          "Proves factual accuracy statistically, not only on hand-picked examples.",
          "-", "Pending"),
         ("1.7", "Competency questions as SPARQL queries with expected answers",
          "Proves the graph answers the questions the ontology was designed for.",
          "Questions are listed in the ontology design; not yet run as a scored table.", "Partial"),
     ]),
    ("Verbaliser and training rows",
     "The sentences say what the graph says, do not leak the answer being tested, and the training rows are well formed.",
     [
         ("2.1", "Leak probe: remove sentence lines one at a time and re-measure the untrained model",
          "Proves held-out tests do not answer themselves: a model that scores well without training means the sentence leaks the answer.",
          "An identifier line let the untrained model find the right crystal 98.8% of the time; removing it dropped that to 12% (2% without geometry). Line removed from all sentences.",
          "Done (Step 16)"),
         ("2.2", "Label-line probe: hide the family / role line at test time",
          "Proves family and role predictions come from chemistry, not from copying a label.",
          "In the 1,000 run, role fell 100% to 85% and family 100% to 44% with the line hidden. K-Ont v2 removed the lines from training; v2 then reaches role 100% and family 98.8% without them.",
          "Done (Steps 22, 36)"),
         ("2.3", "Symmetry-line probe for the structure link",
          "States honestly what information the model uses.",
          "Removing the three symmetry lines takes the structure link from 0.651 to 0.093 MRR (random 0.089): the model matches shared symmetry labels or composition, it does not infer structure from properties.",
          "Done (Steps 19, 23)"),
         ("2.4", "Row checks: vocabulary match between ABox and TBox rows; no row whose negative is its own child or parent",
          "Proves every training row is satisfiable and refers to the same concept names on both sides.",
          "All 6 class and 3 role labels match exactly. Bug found and fixed: 9 of 19 TBox rows had their own child as a negative (an impossible target). The check is now asserted on every build.",
          "Done (Steps 12-13)"),
         ("2.5", "Train/test split audit (polymorph groups kept on one side)",
          "Proves held-out numbers measure generalisation: no test material, or a polymorph of one, appears in training.",
          "0 held-out material sentences and 0 held-out-only crystal sentences in any training row; each polymorph group on one side (3,982 train / 1,018 held out at 5,000).",
          "Done (Steps 17, 22)"),
         ("2.6", "Round trip: parse the facts back out of 200 sentences and compare with the graph",
          "Proves faithfulness: the sentence carries the graph's facts without loss or error.",
          "-", "Pending"),
         ("2.7", "Paraphrase robustness: retrain or evaluate with a second sentence template",
          "Proves results do not depend on one wording.",
          "Two variants (full / no geometry) exist; a paraphrase test has not been run.", "Partial"),
     ]),
    ("K-Ont encoder (general correctness)",
     "K-Ont places classes and unseen individuals correctly in hyperbolic space, keeps OnT's ontology skills, and works beyond the battery domain.",
     [
         ("3.1", "Held-out typing on the 5,000-material KG with pass criteria fixed before the run",
          "Proves unseen individuals are placed under the right classes and the ontology's rules are kept.",
          "Material typed 'substance' 100%, crystal 'crystal structure' 99.7%, TBox rule MRR 0.97, battery role 100% (all 64 anodes), structure family 98.8% (label lines removed). All 5 criteria met.",
          "Done (Step 36)"),
         ("3.2", "Ontology ablation: train without the TBox axioms",
          "Proves the ontology is what gives type reasoning; the text alone is not enough.",
          "Without axioms, typing falls to 64% and TBox MRR from 0.97 to 0.31; role and family (from relation facts) survive.",
          "Done (Step 54)"),
         ("3.3", "Hyperbolic geometry checks in the model's own Poincaré ball vs the untrained OnT",
          "Proves the hyperbolic space has the intended meaning: depth = generality, children outside parents, branches = classes.",
          "Child farther from the centre than its parent in 16/16 axioms (base 12/16); depth vs distance Spearman 0.81 (base 0.67); crystal's own family first 95% by distance, 98.8% via relation (base 30%); 10-NN same family 95% (chance 33%); graph edges rebuilt from distances MAP 0.94 (base 0.40); path vs distance Spearman 0.83 (base 0.43).",
          "Done (Step 62)"),
         ("3.4", "OnT's own benchmark (GALEN) after K-Ont training",
          "Proves no catastrophic forgetting: K-Ont stays a correct ontology encoder.",
          "With the retention recipe (52c), GALEN prediction MRR 0.334-0.339 vs OnT 0.339. Without retention, inference was halved (Step 49).",
          "Done (Steps 49, 52c)"),
         ("3.5", "Seed stability: 3 seeds of the final recipe",
          "Proves the results are not one lucky run.",
          "52c stable across 3 seeds.",
          "Done (Step 55)"),
         ("3.6", "Training design: in-batch negatives vs OnT's borrowed negatives vs teammate's is-a rows, same data",
          "Proves each design choice is needed for the relation to be learned.",
          "Structure-link MRR on unseen materials 0.139 to 1.000 with in-batch negatives; teammate's is-a rows 0.863-0.948; combining adds nothing.",
          "Done (Steps 17, 21)"),
         ("3.7", "Other domains: heart disease (303), MUTAG (340), AIFB (176), PE malware (1,000), same protocol",
          "Proves generality beyond batteries, and reports where it does not help.",
          "Unseen individual typed under its class: heart 100%, MUTAG 100% (OnT 39.4%), AIFB 80.4% (OnT 0%). As a classifier feature: heart +2.2 AUC vs OnT (+4.3 with missing columns), AIFB +0.02 to +0.08; loses on MUTAG; no gain on malware.",
          "Done (Steps 57b, 73; heart)"),
         ("3.8", "Wide-variety benchmark vs hyperbolic models only: DBpedia (9/70/219 classes, mixed domains, 337k entities) and WordNet (74k classes, 7.7k instances), vs Poincaré embeddings, OnT and HiT (released and TBox-trained)",
          "Proves K-Ont's correctness on large public mixed-domain data, against the hyperbolic state of the art.",
          "DBpedia scored (3 K-Ont seeds, 3,940 held-out entities, 219 leaf classes): leaf top-1 K-Ont 91.2 ± 0.2% vs TBox-trained OnT 63.3%, released OnT 60.7%, TBox-trained HiT 35.2%, released HiT 27.5% (K-Ont - OnT +28.1 [26.6, 29.6]); hierarchy-consistent predictions 91.0% vs 55.0%; held-out individual farther out than its class 100% vs 0.4-49.9%. Poincaré embeddings rebuild the seen graph better (MAP 0.79 vs 0.14) but cannot place a held-out entity. WordNet evaluation outstanding; MuRP and RotH baselines queued.",
          "Partial"),
         ("3.9", "Individuals of classes with no training examples (22 of 219 DBpedia classes)",
          "Proves K-Ont generalises to new classes through the ontology, not only to new individuals.",
          "The 22 classes are in the ontology (TBox) but their training individuals were withheld. Leaf top-1 K-Ont 65.9 ± 1.6% vs TBox-trained OnT 56.1%, released OnT 55.5%, HiT 33.9-34.5% (K-Ont - OnT +12.0 [7.5, 16.6]); top class 89.9% vs 84.5%.",
          "Done (Step 79, DBpedia)"),
         ("3.10", "Sensitivity to curvature, dimension and paraphrased input",
          "Proves the result is not tied to one hyperparameter setting.",
          "-", "Pending"),
     ]),
    ("Framework retrieval / ranker",
     "For a new formula, K-Ont ranks the right known crystal framework near the top, better than standard methods.",
     [
         ("4.1", "found@k on 902 held-out materials vs Hautier substitution, composition rule, fine-tuned CrystaLLM",
          "Proves the retriever picks the correct framework more often than established methods.",
          "Combined ranker (prompt features + KG facts + fine-tuned K-Ont retriever), 902 of the 952 held-out materials that have an eligible candidate, first attempt. found@1: K-Ont 60.5%, Hautier 52.1%, composition rule 51.3%, CrystaLLM 48.3%. K-Ont minus Hautier +8.4 [5.5, 11.2] at k=1, +4.5 at k=2, n.s. at k=5/8. A ranker started from plain OnT matches it (60.5%). The release generator uses the composition-only K-Ont retriever (61.1% top-1 framework on the same 902).",
          "Done (Steps 41, 47)"),
         ("4.2", "Element placement: Hautier's mapping and oxidation-state-aware placement vs the simple site rule",
          "Proves the substitution step is chemically consistent with data-mined chemistry.",
          "Hautier placement 60.4% vs 60.5%; oxidation-aware 60.3%: no difference.",
          "Done (Steps 47, 59)"),
         ("4.3", "Coverage funnel and 'framework not in pool' flag",
          "Proves we know when the retriever cannot succeed (the right framework is absent).",
          "Of 952 held-out: 902 have a candidate; the true space group is in the pool for 85.6% (90.9% with the extended pool). Flag: AUC 0.71-0.73; lowest-scoring 10% of targets are 51% uncovered (base 14.4%).",
          "Done (Steps 56, 77)"),
         ("4.4", "Encoder control and learning curve",
          "States honestly what K-Ont's pre-training adds to retrieval.",
          "A plain encoder trained on the same relation also reaches 60.5%; K-Ont's start helps only with 5% of the data. K-Ont's value is one model that both retrieves and reasons over the ontology.",
          "Done (Step 42)"),
         ("4.5", "One final answer per material, stage-wise ablation (300 held-out)",
          "Proves retrieval improves the full selection pipeline, stage by stage.",
          "CrystaLLM first sample 47.3% -> x8 + CHGNet 63.7% -> + K-Ont retrieval 69.3% (+5.7 [1.3, 9.7]) -> + knowledge tie-break 70.7% (+7.0 [2.3, 11.3] over CrystaLLM x8 + CHGNet).",
          "Done (Steps 48, 61)"),
         ("4.6", "Breakdown by structure family and by number of elements",
          "Proves there is no family where the retriever collapses.",
          "-", "Pending"),
         ("4.7", "Written leakage statement for retrieval (no test framework with the same composition in the pool)",
          "Proves found@k is not inflated by near-duplicates.",
          "Polymorph split applied; the explicit audit table is not written.", "Partial"),
     ]),
    ("Formula enumerator and candidate pool",
     "Target formulas are chemically valid, new, and cover the chosen systems.",
     [
         ("5.1", "Charge balance with common oxidation states",
          "Proves every target is chemically plausible.",
          "All formulas charge-balanced (Li+, Al3+, Fe2+/3+, Mn2+/3+/4+, Ni2+/3+, V3+/4+/5+, O2-).",
          "Done (Step 63)"),
         ("5.2", "Novelty of formulas vs Materials Project",
          "Proves the set targets new compositions.",
          "286 of 10,675 formulas (1,170 CIFs) already in MP: 97.3% of formulas new.",
          "Done (Step 68)"),
         ("5.3", "Coverage per system",
          "Proves balanced coverage of the target chemistry.",
          "970 structures in each of the 26 multi-metal systems; ternaries 50-310 (limited by valid formulas); 103 space groups; 1,089 frameworks.",
          "Done (Steps 68, 77)"),
         ("5.4", "Novelty vs ICSD", "Proves novelty against experimental databases too.", "-", "Pending"),
     ]),
    ("Structure builder (one-to-one and host-based templates)",
     "The builder turns a framework plus a formula into a sensible crystal and can rebuild known crystals.",
     [
         ("6.1", "Backtest of host-based (mixed-site) ordering on 657 known multi-metal oxides",
          "Proves the metal-ordering step recovers real structures above chance.",
          "Right ordering first 15.2% vs 6.4% random (+8.8 [6.2, 11.3]).",
          "Done (Step 65)"),
         ("6.2", "Relaxation audit: K-Ont's first pick vs random and lowest-hull picks (4,835 structures relaxed with CHGNet)",
          "Proves K-Ont's choices are closer to stable structures than chance.",
          "K-Ont pick relaxes lower than random: templates +18.9 [10.0, 27.5], mixed +29.8 [19.3, 39.8] (wins minus losses). Stable (<= 0.1 eV/atom): templates 51.8% vs 43.3% random vs 41.0% hull rule; mixed 83.3% vs 79.3% vs 72.0%.",
          "Done (Step 69)"),
         ("6.3", "Host choice on known oxides; distortion on relaxation",
          "States the builder's weak points honestly.",
          "Right host first 46.7% (random 42.9%, hull rule 65.2%); rank does not predict bond validity; templates drop a median 144 meV/atom and change volume 7% on relaxation.",
          "Done (Step 69)"),
         ("6.4", "Novel cathodes: template vs CrystaLLM-large, independent energy check",
          "Tests whether templates add lower-energy structures for new compositions on top of a crystal LLM.",
          "199 compositions, CHGNet, 5 meV/atom tie band. Templates alone vs CrystaLLM-large best of 10: lower 34, tie 126, higher 39 (+1.3 [-4.1, +6.4] meV/atom): comparable overall. Templates + CrystaLLM combined: lower 34, tie 165, higher 0 (-7.5 [-11.8, -4.0]): templates improve the best candidate for 34 of 199. Teammate's E_hull check of those 34: template lower in 32; median 0.025 vs 0.088 eV/atom (method to be confirmed).",
          "Done (Steps 44, 50)"),
         ("6.5", "Backtest of the one-to-one mode reported on its own",
          "Proves each building mode separately.",
          "Part of the 60.5% found@1 in 4.1; not reported as a separate table.", "Partial"),
     ]),
    ("Bond-floor / geometry check",
     "The filter removes unphysical structures and keeps real ones.",
     [
         ("7.1", "Calibration on 451 real Materials Project Li-M-O oxides",
          "Proves a low false-reject rate: real structures pass.",
          "92.5% of real oxides pass. The earlier 0.5 Å clash check passed v1 sets that failed the floors (v1: 54% pass; templates 28.8%, CrystaLLM 2.0%, mixed 92.7%). v2 applies the floors in every build: 100% pass.",
          "Done (Steps 67-68)"),
         ("7.2", "Bond-valence-sum check as an independent filter",
          "Proves geometric validity with a second, independent method.",
          "BVS-valid: K-Ont 97.1% (25,433 / 26,193) vs MatterGen 80.0% (25,395 / 31,744).",
          "Done (Step 78)"),
         ("7.3", "Threshold sensitivity (5 / 10 / 15% allowed stretch) vs downstream stable rate",
          "Proves the chosen threshold is justified, not arbitrary.",
          "-", "Pending"),
     ]),
    ("Electrochemical analysis",
     "The voltage and capacity numbers are right.",
     [
         ("8.1", "Method check on known cathodes (LiCoO2, LiFePO4, LiMn2O4): computed voltage vs experiment / MP",
          "Proves the voltage and capacity method before it is applied to new materials.",
          "-", "Pending"),
         ("8.2", "Voltage and capacity for the S.U.N. candidates from both generators",
          "Proves the generated crystals are useful as cathodes, not only stable.",
          "-", "Pending"),
     ]),
    ("End to end: K-Ont pipeline vs OS-conditioned MatterGen",
     "On the same 31 Li-oxide systems, with the same relaxer (MatterSim) and the same S.U.N. script, the K-Ont pipeline gives more stable, unique and novel crystals.",
     [
         ("9.1", "S.U.N. screen of both full sets (same systems, relaxer, hull and script)",
          "Proves the headline claim on equal terms.",
          "Screened S.U.N. yield at E_hull <= 0.1 eV/atom (MatterSim) on these 31 systems. K-Ont 26,193 vs MatterGen 31,744: stable 56.3% vs 46.8%; novel 98.0% vs 82.2%; S.U.N. 53.5% (14,013) vs 11.9% (3,780).",
          "Done (Step 78)"),
         ("9.2", "On-target rate (all requested elements present)",
          "Proves the generator produces the chemistry it was asked for.",
          "K-Ont 100% vs MatterGen 58.7%.",
          "Done (Step 78)"),
         ("9.3", "S.U.N. by system size",
          "Proves the advantage holds for complex systems, not just simple ones.",
          "S.U.N. by number of elements 3/4/5/6/7: K-Ont 37.0 / 64.9 / 54.3 / 38.2 / 25.3%; MatterGen 16.1 / 13.7 / 10.2 / 8.1 / 8.6%.",
          "Done (Step 78)"),
         ("9.4", "Diversity of compositions",
          "Proves the set is broad, not many copies of a few formulas.",
          "Distinct formulas: K-Ont 10,675 vs MatterGen 3,933.",
          "Done (Step 78)"),
         ("9.5", "Predicted on/below-hull candidates (MatterSim E_hull <= 0)",
          "Reported honestly: this is where MatterGen is stronger.",
          "On or below the hull: MatterGen 204 vs K-Ont 11 (S.U.N. and <= 0: 145 vs 10). K-Ont reuses 1,089 known frameworks; MatterGen is not bound to them.",
          "Done (Step 78)"),
         ("9.6", "K-Ont's own contribution inside the pipeline (CHGNet): K-Ont pick vs random, CHGNet re-pick, CrystaLLM-large as proposer",
          "Proves K-Ont, not only the template idea, adds stability.",
          "Template stable share (E_hull <= 0.1, 400 formulas): K-Ont first pick 51.7%; best of K-Ont's top 3 relaxed 62.7%; CHGNet single-point re-pick 63.2% (its top 3 relaxed 68.0%); pool ceiling 69.5%. Energy fine-tune from plain OnT 60.8% vs from the K-Ont retriever 55.5% (Step 72). K-Ont pick 48.3% vs CrystaLLM-large best of 5 21.7%.",
          "Done (Steps 69-71)"),
         ("9.7", "Equal budget: same number of structures per system for both, bootstrap intervals",
          "Proves the gap is not from set size.",
          "-", "Pending"),
         ("9.8", "Structural novelty: structure types (prototypes) not in MP, for both generators",
          "Answers the main reviewer objection: templates reuse known frameworks, so novelty may be compositional only.",
          "-", "Pending"),
         ("9.9", "Ranker swap under the MatterSim S.U.N. screen: K-Ont vs random / Hautier / composition ranker",
          "Proves K-Ont's ranking adds S.U.N. structures in the final comparison, not only in the CHGNet audit.",
          "Done with CHGNet (9.6); not repeated with MatterSim.", "Partial"),
         ("9.10", "Integrated K-Ont -> MatterGen (K-Ont formulas and oxidation states condition MatterGen) vs MatterGen alone",
          "Proves the two tracks combine into something better than either.",
          "Architecture designed (Step 78); no runs.", "Pending"),
         ("9.11", "Cost: GPU-hours per S.U.N. structure", "Proves practical efficiency.", "-", "Pending"),
     ]),
]

PRIORITY = [
    ("9.8", "Structural novelty (prototypes not in MP)", "Main reviewer objection to template-based generation."),
    ("9.9", "Ranker swap under the MatterSim S.U.N. screen", "Isolates K-Ont's contribution in the final comparison."),
    ("3.8 / 3.9", "Wide-variety hyperbolic benchmark (DBpedia, WordNet) incl. unseen classes", "General correctness of K-Ont vs hyperbolic models; DBpedia scored, WordNet evaluation outstanding."),
    ("9.7", "Equal-budget comparison with intervals", "Removes the set-size objection."),
    ("8.1 / 8.2", "Electrochemistry method check, then candidates", "Turns stable crystals into cathode evidence."),
    ("1.6, 2.6", "Triple audit and sentence round trip", "Cheap, closes data-correctness questions."),
    ("4.6, 4.7, 6.5, 7.3", "Breakdowns, leakage statement, threshold sensitivity", "Robustness tables reviewers expect."),
    ("1.7, 2.7, 3.10, 5.4, 9.10, 9.11", "Remaining checks", "Completeness."),
]

CSS = """
@page { size: A4 landscape; margin: 14mm 13mm 14mm 13mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; color: #1F2937; font-size: 9.4pt; line-height: 1.35; }
h1 { font-size: 19pt; margin: 0 0 4px; color: #7A0F33; }
h2 { font-size: 13pt; margin: 18px 0 3px; color: #7A0F33; page-break-after: avoid; }
.sub { color: #4B5563; margin-bottom: 10px; }
.claim { color: #374151; margin: 0 0 6px; font-style: italic; }
table { width: 100%; border-collapse: collapse; margin: 4px 0 6px; }
th { background: #F3E8EC; text-align: left; padding: 5px 6px; font-size: 8.8pt; border-bottom: 1.5px solid #C9A3B0; }
td { padding: 5px 6px; vertical-align: top; border-bottom: 1px solid #E5E7EB; }
tr { page-break-inside: avoid; }
td.id { width: 3.5%; font-weight: 600; color: #7A0F33; }
td.exp { width: 22%; font-weight: 600; }
td.why { width: 25%; color: #374151; }
td.out { width: 38%; }
td.st { width: 11.5%; white-space: nowrap; }
.pill { display: inline-block; padding: 1px 7px; border-radius: 9px; font-size: 8.4pt; font-weight: 600; }
.done { background: #E3F1E7; color: #1E6B3A; }
.partial { background: #FDF0D5; color: #8A5A00; }
.pending { background: #F1E4E8; color: #8B1E3F; }
.legend span { margin-right: 14px; }
.summary td, .summary th { text-align: center; }
.summary td:first-child, .summary th:first-child { text-align: left; }
.note { color: #4B5563; font-size: 8.8pt; }
"""


def pill(st):
    k = "done" if st.startswith("Done") else ("partial" if st.startswith("Partial") else "pending")
    extra = st[len(st.split(" ")[0]):].strip()
    return f'<span class="pill {k}">{st.split(" ")[0]}</span>' + (f'<br><span class="note">{html.escape(extra)}</span>' if extra else "")


def build():
    e = html.escape
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>K-Ont validation experiments</title><style>{CSS}</style></head><body>"]
    out.append("<h1>K-Ont: validation and correctness experiments, block by block</h1>")
    out.append("<div class='sub'>G025 · experiments done with their outputs, and the experiments still pending. Each row says what the "
               "experiment is, why it is done (the quality of the block it proves), and what it produced. Numbers are from the project "
               "build log (step numbers in the status column). MLFF relaxation / S.U.N. screening and DFT validation are not treated "
               "as blocks here; the MatterSim S.U.N. result is used as reported in block 9.</div>")
    out.append("<div class='legend note'><span>" + pill("Done") + " run, output below</span><span>" + pill("Partial") +
               " run in part, gap stated</span><span>" + pill("Pending") + " not run yet</span></div>")
    # summary
    out.append("<h2>Summary</h2><table class='summary'><tr><th>Block</th><th>Claim to prove</th><th>Done</th><th>Partial</th><th>Pending</th></tr>")
    tot = [0, 0, 0]
    for i, (t, claim, rows) in enumerate(BLOCKS, 1):
        c = [sum(r[4].startswith(k) for r in rows) for k in ("Done", "Partial", "Pending")]
        tot = [a + b for a, b in zip(tot, c)]
        out.append(f"<tr><td><b>{i}. {e(t)}</b></td><td style='text-align:left'>{e(claim)}</td><td>{c[0]}</td><td>{c[1]}</td><td>{c[2]}</td></tr>")
    out.append(f"<tr><td><b>Total</b></td><td></td><td><b>{tot[0]}</b></td><td><b>{tot[1]}</b></td><td><b>{tot[2]}</b></td></tr></table>")
    for i, (t, claim, rows) in enumerate(BLOCKS, 1):
        out.append(f"<h2>Block {i}: {e(t)}</h2><p class='claim'>Claim: {e(claim)}</p>")
        out.append("<table><tr><th>#</th><th>Experiment</th><th>Why it is done: what it proves</th><th>Output</th><th>Status</th></tr>")
        for rid, exp, why, res, st in rows:
            out.append(f"<tr><td class='id'>{rid}</td><td class='exp'>{e(exp)}</td><td class='why'>{e(why)}</td>"
                       f"<td class='out'>{e(res)}</td><td class='st'>{pill(st)}</td></tr>")
        out.append("</table>")
    # pending list
    out.append("<h2 style='page-break-before: always'>Pending experiments</h2>")
    out.append("<table><tr><th>#</th><th>Block</th><th>Experiment</th><th>Why it is needed: what it will prove</th><th>Status</th></tr>")
    for i, (t, claim, rows) in enumerate(BLOCKS, 1):
        for rid, exp, why, res, st in rows:
            if not st.startswith("Done"):
                out.append(f"<tr><td class='id'>{rid}</td><td style='width:14%'>{e(t)}</td><td class='exp'>{e(exp)}</td>"
                           f"<td class='why' style='width:40%'>{e(why)}</td><td class='st'>{pill(st.split(' ')[0])}</td></tr>")
    out.append("</table>")
    out.append("<h2>Suggested order for the pending work</h2><table><tr><th>Priority</th><th>Items</th><th>Experiment</th><th>Reason</th></tr>")
    for k, (ids, what, why) in enumerate(PRIORITY, 1):
        out.append(f"<tr><td class='id'>{k}</td><td style='width:14%'>{e(ids)}</td><td class='exp'>{e(what)}</td><td>{e(why)}</td></tr>")
    out.append("</table></body></html>")
    return "\n".join(out)


def main():
    h = os.path.join(HERE, "G025_KOnt_Validation_Experiments.html")
    p = os.path.join(HERE, "G025_KOnt_Validation_Experiments.pdf")
    open(h, "w", encoding="utf-8").write(build())
    exe = CHROME if os.path.exists(CHROME) else EDGE
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={p}",
                    "file:///" + h.replace("\\", "/")], check=True, capture_output=True)
    print("wrote", p, os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
