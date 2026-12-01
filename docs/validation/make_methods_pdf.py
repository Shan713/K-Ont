"""K-Ont validation experiments: how each one is done (methods), for every done and planned experiment -> PDF.

Companion to make_validation_pdf.py (same blocks and ids; that file lists the outputs, this one the procedures).

    .venv\\Scripts\\python docs\\validation\\make_methods_pdf.py
    -> docs/validation/G025_KOnt_Validation_Methods.pdf (+ .html)
"""
import html
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_validation_pdf import BLOCKS, CHROME, EDGE, HERE, pill  # noqa: E402

# id: (data, [steps], metric, control / baseline, pass criterion, script)
M = {
    # ---------------- Block 1
    "1.1": ("battGPT ontology v0.3.2 (OWL 2 DL; extends EMMO and BattINFO).",
            ["Load the ontology with its imports closure in Protégé / OWL API.",
             "Classify with ELK (EL profile) and with HermiT (full OWL 2 DL).",
             "List unsatisfiable classes and check overall consistency.",
             "Check that the 9 structure-family leaves are declared pairwise disjoint, and that the disjointness is respected after classification."],
            "consistent yes/no; number of unsatisfiable classes", "two independent reasoners must agree",
            "consistent, 0 unsatisfiable classes", "Protégé + ELK / HermiT"),
    "1.2": ("Each KG build (250, 1,000, 5,000 materials).",
            ["Run the pipeline's last stage (validate and export) after every build.",
             "Check each material node has its required links (crystal, unit cell, sites, properties).",
             "Check all lattice values are positive and every node carries provenance.",
             "Re-read the exported Turtle / RDF-XML / JSON-LD to confirm the files parse.",
             "On any failed fetch, retry (30 s to 4 min); if it still fails, stop. Never write a placeholder."],
            "number of failed checks", "-", "0 failures; build stops rather than writes placeholders",
            "battGPT scripts/populate_kg_ont.py (validate stage)"),
    "1.3": ("The 250-material KG built on the original machine; the same battGPT commit (50e635c) and cached candidate list.",
            ["Check out the exact battGPT commit used for the original KG.",
             "Run the population with the saved candidate list (--use-cache) on the second machine.",
             "Compare the selected material IDs with the original.",
             "Compare node counts by type (materials, crystals, sites, bonds, property nodes) and total triples.",
             "Trace any triple-count difference to its cause."],
            "set equality of IDs; equality of counts", "the original build", "identical materials; any difference explained",
            "battGPT scripts/populate_kg_ont.py --use-cache"),
    "1.4": ("1,000-material KG; the ontology's 91 terms.",
            ["Count which ontology terms appear in the KG at least once.",
             "For each unused term, decide whether Materials Project could supply it.",
             "Fix the pipeline for every term MP can fill (property subclasses, oxidation states by bond valence, SMACT validity, crystal-system link, live electrode data).",
             "Rebuild and recount."],
            "terms used / 91", "before vs after the fix", "every MP-fillable term used",
            "battGPT pipeline (triple_generator.py, pymatgen_processor.py)"),
    "1.5": ("LiFePO4 (mp-19017) and the 5-material demo graph.",
            ["Export the LiFePO4 subgraph (176 nodes).",
             "List each value next to its Materials Project source for checking: band gap, formation energy, E above hull, density, voltage, capacity, space group, lattice, sites, oxidation states.",
             "Open the 5-material demo in Protégé and go through the faculty-verification checklist."],
            "values matching / checked", "Materials Project", "all checked values match", "Protégé; MP website"),
    "1.6": ("Final 5,000-material KG; Materials Project API (live).",
            ["Draw 200 triples at random, stratified by predicate type (structure, property, site, label).",
             "For each, fetch the source value from MP (or recompute with pymatgen for derived facts such as bonds and oxidation states).",
             "Mark each triple correct / wrong / not checkable, with numeric tolerance (e.g. 1e-3 relative).",
             "Report accuracy with a 95% binomial interval, per predicate type."],
            "accuracy [95% CI]", "MP API values", ">= 99% correct", "new script (planned)"),
    "1.7": ("Ontology competency questions (unit cell and space group; sites and coordination; bonds; DFT properties; structure family; role; cell properties).",
            ["Write each competency question as a SPARQL query.",
             "Write the expected answer for a set of reference materials (e.g. the 5 demo materials) by hand from MP.",
             "Run the queries on the KG and compare with the expected answers."],
            "questions answered correctly / total", "hand-written answers", "all answered correctly", "SPARQL (rdflib), planned"),
    # ---------------- Block 2
    "2.1": ("250-material KG sentences; the untrained OnT-galen model; 51 held-out materials.",
            ["Score each material's own crystal among all 250 by plain hyperbolic distance with the UNTRAINED model.",
             "Remove one candidate leak line at a time (identifier line, copied band gap / energy, structure pointer, shared geometry) and re-score.",
             "A line whose removal collapses the untrained score is a leak: remove it permanently.",
             "Re-run all trained experiments on the fixed sentences."],
            "untrained MRR / H@1", "random MRR 0.024", "untrained model near chance after the fix",
            "abox/verbalize.py, abox/h2h_field_probe.py"),
    "2.2": ("1,000- and 5,000-material KGs; held-out materials.",
            ["Train K-Ont as usual.",
             "At test time, delete the line that states the family / role from the held-out sentences.",
             "Re-predict family and role; compare with the majority-class rate.",
             "If accuracy drops to the majority rate, the label was copied: remove the line from training sentences (K-Ont v2) and re-test."],
            "family / role accuracy with the line hidden", "majority class (always-cathode 84%, always-NASICON 47%)",
            "well above majority without the line", "abox/phase5_checks.py"),
    "2.3": ("1,000-material KG, no-geometry variant; held-out materials.",
            ["Remove the space-group, crystal-system and family lines from material sentences at test time only.",
             "Score the material-to-crystal link (MRR among held-out crystals).",
             "Separately, retrain without these lines (Step 23) and re-score, including polymorph groups."],
            "MRR; polymorph accuracy", "random MRR 0.089; polymorph random 0.651",
            "report what information the link relies on", "abox/strip_material_structure.py, abox/h2h_eval.py"),
    "2.4": ("Merged TBox + ABox training rows.",
            ["Check every class / role name used by ABox rows exists exactly in the TBox concept list.",
             "Fan out TBox rows to one negative per row.",
             "Drop any row whose negative equals its own parent or its own child (unsatisfiable).",
             "Assert both checks on every build, so a regression fails loudly."],
            "mismatched names; self-negative rows", "-", "0 and 0", "merge_datasets.py"),
    "2.5": ("All splits (250: 199/51; 1,000: 803/197; 5,000: 3,982/1,018).",
            ["Split materials 80/20 with a fixed seed, stratified by structure family.",
             "Keep each polymorph group (same formula) on one side, and each material with its crystal.",
             "Filter entities to the training side BEFORE any row is built.",
             "Search all training rows for any held-out sentence (as child, relation concept, filler or hard negative)."],
            "held-out sentences found in training rows", "-", "0", "abox/split.py, abox/rows.py --split"),
    "2.6": ("200 random sentences from the 5,000 KG.",
            ["Write a parser for the sentence template (label: value lines).",
             "Parse each sentence back into (property, value) pairs.",
             "Compare with the KG triples of that individual: missing, extra or changed facts.",
             "Report recovery rate per property."],
            "facts recovered / facts in KG", "the KG itself", ">= 99% recovered, 0 changed", "planned"),
    "2.7": ("5,000-material KG.",
            ["Write a second sentence template with different wording and line order (same facts).",
             "Either retrain K-Ont on it, or evaluate the trained model on held-out sentences in the new wording.",
             "Compare typing, role / family and retrieval with the original wording; 3 seeds."],
            "difference in each metric", "original wording", "difference within seed noise", "abox/verbalize.py (variant), planned"),
    # ---------------- Block 3
    "3.1": ("5,000-material KG: 3,982 trained, 1,018 held out.",
            ["Fix the pass criteria before training (typing >= 95%, TBox MRR >= 0.9, role > 84%, family > 47%).",
             "Train K-Ont v2 (OnT losses + in-batch negatives, TBox share 15%).",
             "Typing: rank all class names for each held-out sentence by OnT's subsumption score; check the true class is first.",
             "TBox rules: rank parents of held-out TBox queries (MRR).",
             "Role / family: through the learned relation, with the label lines removed."],
            "accuracy, MRR", "untrained model; majority class", "all five criteria met", "abox/phase5_checks.py"),
    "3.2": ("Same split as 3.1.",
            ["Train K-Ont with the TBox axiom rows removed; everything else identical.",
             "Re-run the 3.1 measurements.",
             "Compare each metric with the full model."],
            "typing, TBox MRR, role, family", "full K-Ont", "a clear drop shows the ontology is used", "abox/kont_ablation.py"),
    "3.3": ("Trained K-Ont (5,000 run) and the untrained OnT-galen; held-out items; the ontology graph.",
            ["Encode every class and held-out individual; measure distance from the origin (d0) in the model's Poincaré ball (c = 1/384).",
             "Depth: d0 by ontology level; Spearman(level, d0).",
             "Order: for every subclass axiom, is the child farther out than its parent?",
             "Branch: rank the 9 family classes for each held-out crystal, by plain distance and via the learned relation rotation.",
             "Neighbours: share of the 10 nearest crystals with the same family.",
             "Faithfulness: rebuild the ontology graph edges from distances (MAP, Nickel and Kiela protocol); Spearman(path length, distance).",
             "Maps: tangent vectors -> 2-D by uncentred SVD -> reset each radius to its exact d0 -> unit disk."],
            "Spearman, % order, top-1, MAP", "untrained OnT; chance", "K-Ont above the base on every check",
            "abox/hyperbolic_proof.py, abox/hyperbolic_plots.py"),
    "3.4": ("GALEN (the OnT paper's benchmark), its prediction and inference test sets.",
            ["Evaluate released OnT on GALEN with the paper's protocol.",
             "Evaluate K-Ont trained only on the battery KG.",
             "Evaluate K-Ont trained with retention (KG + 20,000 GALEN concepts + 23 relation phrases, recipe 52c)."],
            "GALEN prediction / inference MRR", "released OnT", "within a few points of OnT", "abox/ont_galen_eval.py"),
    "3.5": ("Recipe 52c.", ["Train with 3 different seeds.", "Re-run the 3.1, 3.4 and retrieval evaluations on each.", "Report mean ± sd."],
            "sd of each metric", "-", "sd small relative to the effects reported", "abox/ont_galen_eval.py, abox/phase5_checks.py"),
    "3.6": ("250-material KG, Step 17 split (199 / 51), leak-free sentences.",
            ["M1: relation rows + in-batch negatives (another row's crystal is the wrong answer).",
             "M2: the teammate's is-a rows with explicit wrong crystals, no in-batch term.",
             "M3: both together.",
             "Score each held-out material against the 51 held-out crystals three ways (rotation, encoded text concept, plain distance), so no method is favoured."],
            "MRR among held-out crystals", "standard OnT negatives", "the chosen design is best or equal",
            "abox/rows.py --hasstructure, abox/h2h_eval.py"),
    "3.7": ("Heart (UCI Cleveland, 303 patients), MUTAG (340 compounds), AIFB (176 researchers), PE malware (1,000 files); each with its own ontology.",
            ["Remove the label link (diagnosis / mutagenic / research group / malware) from the graph.",
             "Stratified 5-fold x 2 split; inside each fold retrain K-Ont on that fold's training individuals only.",
             "Typing: is each held-out individual placed under its class by the subsumption score?",
             "Features: embeddings -> tangent space -> PCA 16; five classifiers (LogReg, RF, RBF-SVM, gradient boosting, MLP).",
             "Compare raw table, OnT concept features, untrained encoder, K-Ont; paired Wilcoxon over the 10 folds."],
            "typing %, AUC, accuracy, macro-F1", "OnT; untrained encoder; raw table", "report wins and losses",
            "heart/kont_heart.py, malware/kont_malware.py, bench/kont_rdf.py"),
    "3.8": ("DBpedia (Thing > 9 > 70 > 219 classes; 60 training and 20 held-out Wikipedia abstracts per class) and WordNet nouns (74,385 classes; 7,676 instance nouns described by their gloss; 80/20).",
            ["Build each TBox as OWL and turn it into OnT training data with OnT's own prepare step.",
             "Models, all in a Poincaré ball: Poincaré embeddings (32-d, transitive closure, Riemannian Adam); OnT and HiT released; OnT and HiT trained on the TBox only; K-Ont = TBox + training individuals (3 seeds).",
             "For every LM model, tune the subsumption weight lambda on validation individuals (same grid for all).",
             "Held-out typing at each level (top-1, Hits@10, MRR), hierarchy consistency, is-a F1 (threshold tuned on validation, 1 sibling + 4 random negatives per positive).",
             "Geometry: order (child farther out), depth Spearman, 10-NN purity vs chance, graph MAP and path Spearman (seen graph for all models; held-out graph for LM models).",
             "Bootstrap 95% intervals; paired bootstrap K-Ont minus each model."],
            "as listed", "Poincaré emb., OnT, HiT (released and TBox-trained)", "K-Ont >= best baseline, intervals not overlapping 0",
            "bench/hyper_bench.py, bench/hyper_report.py"),
    "3.9": ("DBpedia: 22 of the 219 leaf classes get no training individuals (kept in the TBox); 20 test entities each.",
            ["Choose the 22 classes at random among leaves whose parent has >= 3 children.",
             "Train every model without any individual of these classes.",
             "Score leaf, mid and top-level typing of their test entities as in 3.8."],
            "top-1 at each level", "same baselines as 3.8", "well above chance; top level close to seen classes",
            "bench/hyper_bench.py (split 'unseen')"),
    "3.10": ("5,000 KG and DBpedia.",
             ["Retrain K-Ont with curvature scaled x0.5 and x2, and with a 768-d encoder (MPNet).",
              "Evaluate with paraphrased sentences (2.7).",
              "Report every metric of 3.1 / 3.8 per setting."],
             "change in each metric", "default setting", "conclusions unchanged", "planned"),
    # ---------------- Block 4
    "4.1": ("Template pool = 3,982 KG training materials with known structures; 902 held-out materials with a candidate of the same anonymous formula.",
            ["For each held-out formula, list pool materials with the same anonymous formula (e.g. ABCD4).",
             "Rank them with each method: K-Ont retriever score, Hautier substitution probability, composition similarity; or sample fine-tuned CrystaLLM.",
             "Build the top-k templates by substitution (cell scaled by radii) and relax with CHGNet.",
             "Count a hit when pymatgen StructureMatcher (0.2 / 0.3 / 5°) matches the known structure.",
             "Paired bootstrap of K-Ont minus each baseline at each k."],
            "found@k for k = 1, 2, 3, 5, 8", "Hautier, composition rule, CrystaLLM", "K-Ont best at k = 1 with interval above 0",
            "abox/kg_template_gen.py, abox/kg_substitution.py"),
    "4.2": ("Same 902 materials.",
            ["Keep K-Ont's ranking; replace the element-to-site rule with Hautier's most probable mapping.",
             "Second variant: oxidation-state-aware placement (bond valence).",
             "Re-run found@k."],
            "found@k", "simple site rule", "no difference = rule already chemically consistent", "abox/kg_substitution.py, abox/kg_os_template.py"),
    "4.3": ("952 held-out materials; base and extended (+5,267) pools.",
            ["Funnel: candidate exists -> some candidate has the true space group (coverage) -> true structure in the first 8 / first pick.",
             "For uncovered targets, compare K-Ont's top-1 score and the number of candidates with covered ones (AUC).",
             "Rate of uncovered targets among the lowest-scoring 10% / 20%."],
            "coverage %, AUC", "base rate of uncovered (14.4%)", "a usable low-confidence flag", "bench/coverage_flag.py, abox/kg_ext_eval.py"),
    "4.4": ("Same retrieval task.",
            ["Train the retriever from K-Ont and from a plain encoder, on 5%, 10%, 25%, 50%, 100% of the KG relation data.",
             "Measure found@1 for each."],
            "found@1 vs data share", "plain encoder", "report where K-Ont's start helps", "abox/kg_learning_curve.py"),
    "4.5": ("300 held-out materials.",
            ["Stage 0: CrystaLLM first sample.",
             "Stage 1: CrystaLLM x8, CHGNet picks the lowest energy.",
             "Stage 2: + 3 K-Ont templates in the candidate set.",
             "Stage 3: + validation (composition, clashes, volume).",
             "Stage 4: + knowledge tie-break (within 10 meV/atom, K-Ont's rank decides).",
             "Score the single final answer against the known structure; paired bootstrap per stage."],
            "% matching the known structure", "CrystaLLM x8 + CHGNet", "each added stage >= previous", "abox/kg_pipeline_select.py, abox/kont_pipeline.py"),
    "4.6": ("902 held-out materials of 4.1.", ["Group by structure family and by number of elements.", "Report found@1 / found@3 per group with intervals, for K-Ont and Hautier."],
            "found@k per group", "Hautier per group", "no group where K-Ont is far below Hautier", "planned (from 4.1 outputs)"),
    "4.7": ("Pool and held-out sets of 4.1.",
            ["For each held-out target, list pool materials with the same reduced formula or a StructureMatcher-equivalent structure.",
             "Confirm none exist (polymorph groups were split together), or remove them and re-score."],
            "near-duplicates found", "-", "0, or results unchanged after removal", "planned"),
    # ---------------- Block 5
    "5.1": ("The 31 Li-oxide systems (Li + 1-5 of Al, Fe, Mn, Ni, V + O).",
            ["Enumerate small-integer compositions per system.",
             "Keep a formula only if some assignment of the allowed oxidation states sums to zero.",
             "Re-check every released formula independently with pymatgen's oxidation-state guesser."],
            "% charge-balanced", "-", "100%", "abox/gen30k_compositions.py"),
    "5.2": ("10,675 released formulas; MP entries of every sub-system.", ["Reduce each formula.", "Look it up among MP entries of its chemical system."],
            "% formulas not in MP", "-", "report", "abox/gen30k_package.py, abox/gen30k_audit.py (fetch)"),
    "5.3": ("Release manifest.", ["Count structures, formulas, space groups and frameworks per system."], "counts per system", "-",
            "970 per multi-metal system", "abox/gen30k_package.py, bench/coverage_flag.py"),
    "5.4": ("Released formulas; ICSD (licence needed) or the OQMD / Alexandria open sets as a proxy.",
            ["Look up each reduced formula in ICSD (or the proxy).", "Report the share not found, per system."],
            "% new", "-", "report", "planned"),
    # ---------------- Block 6
    "6.1": ("657 known multi-metal Li-M-O oxides from Materials Project.",
            ["For each, take its single-metal host framework as the generator would.",
             "Place the metals on the host's metal sites by lowest Ewald energy (pymatgen ordering).",
             "Compare the top-ranked ordering with the real structure (StructureMatcher), against a random ordering."],
            "found@1", "random ordering", "above random with interval above 0", "abox/gen30k_mixed.py"),
    "6.2": ("400 template formulas + 300 mixed-site formulas from the 30k set (4,835 structures).",
            ["Per formula, build K-Ont's first 4 valid frameworks, the valid one with the lowest E_hull, and 3 random valid others, exactly as the generators build them.",
             "Relax all with CHGNet (fmax 0.1 eV/Å, 300 steps, cell free).",
             "E above the MP hull (MP entries of every sub-system).",
             "Compare K-Ont's first pick with a random pick and with the lowest-hull rule: wins minus losses, and stable share (<= 0.1 eV/atom)."],
            "wins - losses; stable %", "random pick; lowest-hull rule", "K-Ont pick lower and more often stable", "abox/gen30k_audit.py (table)"),
    "6.3": ("Known multi-metal oxides (host backtest); v1 templates; relaxed structures of 6.2.",
            ["Host backtest: is K-Ont's top host one that rebuilds the real structure? vs random and lowest-hull hosts.",
             "Bond-floor pass rate by K-Ont rank.",
             "Energy drop and volume change from template to relaxed structure."],
            "% right host; pass by rank; meV/atom, % volume", "random; hull rule", "report (weak points)", "abox/gen30k_audit.py (hosts, bonds)"),
    "6.4": ("199 novel cathode compositions (substitution children of KG parents).",
            ["Generate a K-Ont template and a CrystaLLM-large sample for each.",
             "Relax both with CHGNet; compare energy per atom.",
             "Send the 34 lowest-energy pairs to the teammate for an independent E_hull calculation."],
            "lower / higher counts; median E_hull", "CrystaLLM-large", "template lower in most pairs", "abox/novel_template.py, abox/novel_chgnet.py, abox/novel_dft_export.py"),
    "6.5": ("902 held-out materials of 4.1.", ["Restrict to targets built in one-to-one substitution mode.", "Report found@k for that mode alone."],
            "found@k", "Hautier in the same mode", "report", "planned (from 4.1 outputs)"),
    # ---------------- Block 7
    "7.1": ("451 real Li-M-O oxides from Materials Project; the v1 (30,070) and v2 (26,193) generated sets.",
            ["From the real oxides, take the shortest observed bond for each element pair: the floor.",
             "A structure passes if no bond is shorter than its floor after allowing <= 10% cell stretch.",
             "Measure the pass rate of the real oxides (false rejects) and of each generated source.",
             "Apply the floors inside every builder (v2) and confirm 100% pass."],
            "% pass", "real oxides", "real pass rate high (low false rejects)", "abox/gen30k_templates.py, abox/gen30k_mixed.py (floors at build)"),
    "7.2": ("Relaxed structures of both generators.", ["Assign oxidation states by bond-valence sums (pymatgen BVAnalyzer).", "Count structures where an assignment exists."],
            "% BVS-valid", "MatterGen set", "report", "team's sun_summary.py; bench/mattersim_sun_compare.py"),
    "7.3": ("Template formulas of 6.2.", ["Rebuild with 5%, 10% and 15% allowed stretch.", "Relax with CHGNet and compare stable share and the number of structures kept."],
            "stable % vs kept", "10% (chosen)", "10% near the best trade-off", "planned"),
    # ---------------- Block 8
    "8.1": ("LiCoO2, LiFePO4, LiMn2O4 and their delithiated phases; experimental voltages; MP electrode data (in the KG for 296 materials).",
            ["Compute the average intercalation voltage from total energies of lithiated / delithiated structures (V = -dE / n e).",
             "Use the same energy model as for the candidates.",
             "Compare with experiment and with MP; compute theoretical capacity from the formula."],
            "voltage error (V); capacity", "experiment, MP", "within about 0.3 V", "planned"),
    "8.2": ("S.U.N. structures of both generators (sample per system).",
            ["Build delithiated structures (remove Li, relax).", "Compute average voltage and capacity as in 8.1.", "Compare the distributions of the two generators."],
            "voltage, capacity, energy density", "MatterGen set", "report", "planned"),
    # ---------------- Block 9
    "9.1": ("K-Ont v2 release (26,193) and OS-conditioned MatterGen (31,744), same 31 systems.",
            ["Relax every structure with MatterSim (team HPC).",
             "E above the same reference hull; stable = E_hull <= 0.1 eV/atom.",
             "Unique: StructureMatcher among the set; novel: not matched to any MP structure.",
             "S.U.N. = stable and unique and novel; same sun_summary.py for both."],
            "% stable, novel, S.U.N.", "MatterGen", "K-Ont higher S.U.N. rate", "team sun_summary.py; bench/mattersim_sun_compare.py"),
    "9.2": ("Both sets.", ["Check the elements of every structure against its target system."], "% on target", "MatterGen", "report", "sun_summary.py"),
    "9.3": ("Both sets, per system.", ["Group the 31 systems by number of elements (3-7).", "Sum S.U.N. counts per group and divide by the group size."],
            "S.U.N. % by system size", "MatterGen", "report", "bench/mattersim_sun_compare.py"),
    "9.4": ("Both sets.", ["Count distinct reduced formulas containing Li and O."], "distinct formulas", "MatterGen", "report", "sun_summary.py"),
    "9.5": ("Both sets.", ["Count structures with E_hull <= 0, and those that are also S.U.N."], "count on / below the hull", "MatterGen", "report honestly", "sun_summary.py"),
    "9.6": ("Candidate energy table of 6.2; 120 template + 20 mixed formulas for CrystaLLM-large.",
            ["CHGNet single-point energy of every K-Ont candidate; pick the lowest.",
             "Relax K-Ont's top 3; keep the lowest. Compare with the pool ceiling.",
             "CrystaLLM-large: 5 samples per formula, same bond floors and relaxation; alone, and added to K-Ont's top 3."],
            "stable share of the chosen structure", "K-Ont first pick; random; CrystaLLM-large", "report each gain with intervals",
            "abox/gen30k_rerank.py, abox/gen30k_large.py"),
    "9.7": ("Both sets.", ["Per system, subsample both generators to the same number of structures (the smaller of the two).", "Recompute stable / novel / S.U.N.; 1,000 bootstrap resamples."],
            "S.U.N. % [95% CI]", "MatterGen", "gap holds with interval above 0", "planned"),
    "9.8": ("S.U.N. structures of both sets; Materials Project structures of the same systems.",
            ["Reduce each structure to its prototype (anonymous formula + space group + Wyckoff sequence, e.g. pymatgen / AFLOW prototype matching).",
             "Mark a prototype as new if no MP structure shares it.",
             "Report new-prototype share and the number of distinct prototypes per generator."],
            "% new prototypes; distinct prototypes", "MatterGen", "report honestly (templates expected low)", "planned"),
    "9.9": ("The 30k formulas.",
            ["Rebuild the set with the K-Ont ranker replaced by: random framework, Hautier probability, composition rule (same builders, same floors).",
             "Relax with MatterSim and run the same S.U.N. script.",
             "Compare S.U.N. rate of each variant with the K-Ont set (paired by formula)."],
            "S.U.N. % per ranker", "random, Hautier, composition rule", "K-Ont highest with interval above 0", "abox/gen30k_templates.py (ranker option), planned"),
    "9.10": ("K-Ont S.U.N. formulas and their oxidation states; the teammate's OS-conditioned MatterGen.",
             ["Condition MatterGen on K-Ont S.U.N. formulas and oxidation states.",
              "Add K-Ont's labelled S.U.N. structures to the adapter's training data.",
              "Generate the same number per system; run the same S.U.N. screen; compare with MatterGen alone and with K-Ont alone."],
             "S.U.N. %, on-target %, new prototypes", "MatterGen alone; K-Ont alone", "combined better than either", "planned (architecture, Step 78)"),
    "9.11": ("Both pipelines.", ["Log GPU and CPU time for each stage (training, generation, relaxation, screening).", "Divide by the number of S.U.N. structures."],
             "GPU-hours per S.U.N. structure", "MatterGen", "report", "planned"),
}

CSS2 = """
.exp-card { border: 1px solid #E5E7EB; border-left: 4px solid #A4123F; border-radius: 4px; padding: 7px 10px 6px; margin: 7px 0;
            page-break-inside: avoid; }
.exp-head { font-weight: 700; color: #1F2937; font-size: 10pt; }
.exp-head .rid { color: #7A0F33; margin-right: 6px; }
.why2 { color: #374151; margin: 3px 0 4px; }
.grid { display: grid; grid-template-columns: 120px 1fr; gap: 2px 10px; font-size: 9pt; }
.grid .k { color: #6B7280; font-weight: 600; }
ol { margin: 2px 0 2px 18px; padding: 0; }
ol li { margin: 1px 0; }
.res { color: #1F2937; }
"""


def build():
    from make_validation_pdf import CSS
    e = html.escape
    o = [f"<!doctype html><html><head><meta charset='utf-8'><title>K-Ont validation methods</title><style>{CSS}{CSS2}</style></head><body>"]
    o.append("<h1>K-Ont: how each validation experiment is done</h1>")
    o.append("<div class='sub'>G025 · methods for every done and planned experiment, block by block. Companion to "
             "<i>G025_KOnt_Validation_Experiments.pdf</i> (same numbering): that document gives the outputs, this one gives the "
             "procedure. Each experiment lists the data used, the steps, what is measured, what it is compared against, the pass "
             "criterion, and the script. MLFF relaxation / S.U.N. screening and DFT validation are not treated as blocks; the "
             "MatterSim S.U.N. screen is used as the measurement in block 9.</div>")
    o.append("<h2>Common protocol (applies to every block)</h2><ol>"
             "<li><b>Held-out data:</b> every score is on items never seen in training; splits are made before any training row is built, "
             "with a fixed seed, and checked by searching the training rows for held-out text.</li>"
             "<li><b>Controls:</b> each result is compared with chance, with the untrained start model, and with the strongest available "
             "baseline (hyperbolic models only for the encoder; Hautier substitution for retrieval; MatterGen end to end).</li>"
             "<li><b>Statistics:</b> 3 seeds (mean ± sd) where training is involved; otherwise 1,000-2,000 bootstrap resamples for "
             "95% intervals; paired bootstrap or Wilcoxon for method differences on the same items.</li>"
             "<li><b>Criteria first:</b> pass criteria are written before the run where possible (e.g. Step 36), and negative results are kept.</li>"
             "<li><b>Structure matching:</b> pymatgen StructureMatcher (ltol 0.2, stol 0.3, angle 5°) decides 'same structure'.</li>"
             "<li><b>Reproducibility:</b> every number is produced by a script in the repository; commands and outputs are in the build log.</li></ol>")
    for i, (t, claim, rows) in enumerate(BLOCKS, 1):
        o.append(f"<h2 style='page-break-before: always'>Block {i}: {e(t)}</h2><p class='claim'>Claim: {e(claim)}</p>")
        for rid, exp, why, res, st in rows:
            data, steps, metric, ctrl, crit, script = M[rid]
            o.append(f"<div class='exp-card'><div class='exp-head'><span class='rid'>{rid}</span>{e(exp)} &nbsp;{pill(st.split(' ')[0])}</div>"
                     f"<div class='why2'><b>Why:</b> {e(why)}</div><div class='grid'>"
                     f"<div class='k'>Data</div><div>{e(data)}</div>"
                     f"<div class='k'>Steps</div><div><ol>{''.join(f'<li>{e(s)}</li>' for s in steps)}</ol></div>"
                     f"<div class='k'>Measured</div><div>{e(metric)}</div>"
                     f"<div class='k'>Compared with</div><div>{e(ctrl)}</div>"
                     f"<div class='k'>Pass criterion</div><div>{e(crit)}</div>"
                     f"<div class='k'>Script</div><div><code>{e(script)}</code></div>"
                     + (f"<div class='k'>Result</div><div class='res'>{e(res)}</div>" if res != "-" else "") +
                     "</div></div>")
    o.append("</body></html>")
    return "\n".join(o)


def main():
    missing = [r[0] for _, _, rows in BLOCKS for r in rows if r[0] not in M]
    assert not missing, missing
    h = os.path.join(HERE, "G025_KOnt_Validation_Methods.html")
    p = os.path.join(HERE, "G025_KOnt_Validation_Methods.pdf")
    open(h, "w", encoding="utf-8").write(build())
    exe = CHROME if os.path.exists(CHROME) else EDGE
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={p}",
                    "file:///" + h.replace("\\", "/")], check=True, capture_output=True)
    print("wrote", p, os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
