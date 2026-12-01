# Build log — extending OnT to a populated knowledge graph

This is a running, plain-language log of every step in this project: what we did, why, and what it
means. Read top to bottom in order — each entry assumes you've read the ones before it. The
design questions and their answers are logged too, not just the code, because the "why" is the
part that doesn't show up in a diff.

Background reading: [`ONT_ABOX_EXTENSION.md`](../ONT_ABOX_EXTENSION.md) is the original design
spec. Some of it is now out of date (it was written against an older ontology and a since-deleted
9.6M-line KG) — this log calls out every place where we deviated from it and why.

---

## Step 0 — What we're actually building

**The goal in one sentence:** OnT is a model that learns to place *ontology class names* (like
"substance", "crystal") on a map (technically: a hyperbolic embedding space) so that
general/specific relationships between classes turn into distances on the map. We want it to also
place *real materials* (like "LiFePO4") on that same map, using their actual chemistry — not just
the class they belong to.

**Why that's not automatic:** OnT was built to read an ontology file (OWL/TBox) and walk its class
hierarchy. It never opens the *populated* knowledge graph (the ABox — real named things like
`mp-10178`, with real numbers attached). So by default, OnT has no idea materials exist.

**What we're adding:** a pipeline that turns each material (and its crystal, elements, etc.) into
an English sentence, adds that sentence to OnT's training data in the exact same format OnT
already uses for classes, and — separately — keeps the real numeric values (band gap, formation
energy, ...) as a plain list of floats. Text goes through OnT's model. Numbers get glued on after
training, because a language model reads "0.00" and "8.00" as similar-looking text, not as
different magnitudes (we verified this with a probe — see §8.1 of the spec doc).

---

## Step 1 — Checked what actually exists on this machine before touching anything

Before writing any code we checked:

- **The OnT and CrystaLLM source code** — not present locally. Cloned fresh from the real GitHub
  repos you pointed us to (`HuiYang1997/OnT`, `lantunes/CrystaLLM`) and read the actual training
  code, not just the paper/README, because the design doc turned out to describe the row format
  slightly wrong (see Step 2).
- **The populated KG** — the 9.6M-line, ~5,000-material graph the design doc describes no longer
  exists on this machine. What exists is `output/battgpt_kg_cathodes/battery_kg.ttl` in the parent
  `battGPT` repo: only **10 materials**, built against the *current* ontology (v0.3.2). We
  confirmed this is a different shape from what the doc assumes (different class names for
  crystals, different property-node layout, no bulk/shear modulus, battery-cell voltage/capacity
  living on a separate node) by loading it with `rdflib` and inspecting a real material's full
  neighbourhood by hand, not by trusting the doc's example block.
- **The Materials Project API key** in `.env` — tested it live (`mp_api.client.MPRester`), both a
  single-ID fetch and a composition search. Both work.

**Why check instead of assuming the doc is right:** the doc was accurate when written, but the
ontology and the KG have both moved on since. Building on stale assumptions would mean writing code
against data that no longer exists.

---

## Step 2 — Read the real OnT training code (the doc had the row format wrong)

OnT trains on rows read from JSONL files. There are two *kinds* of rows, and the doc's write-up
blurred them together:

1. **`train.jsonl`** — "is-a" rows: `{"child": "...", "parent": "...", "negative": ["...", ...]}`.
   Example: child = "LiFePO4 sentence", parent = "substance", negative = ["crystal", "element"].
   The *loader* (`ont/data/load.py`) only keeps the **first** negative in that list per row — if
   you write four negatives on one line, three are silently thrown away. So we generate **one row
   per negative** instead of stuffing a list into one row.

2. **`train_exist.jsonl`** — relation rows: `{"Concept": "...", "role": "...", "con": "..."}`.
   Example: Concept = "LiFePO4 sentence", role = "has structure", con = "its crystal's sentence".
   **These rows carry no negatives of their own.** The training loss
   (`ont/losses/logical_loss.py: LogicalConstraintLoss.exist_loss`) borrows its negatives from
   whatever `train.jsonl` batch happens to be running at the same time. This matters a lot for our
   plan to use "hard negatives" (e.g. a crystal from a similar but wrong material) for the
   `hasStructure` relation — that has to happen through the type-row negatives, not by attaching a
   `negative` field to an exist row, because there's no such field to attach it to.

We verified both of these by reading `ont/data/load.py` and `ont/losses/logical_loss.py` directly,
not by re-reading the doc more carefully — the doc's `train_exist.jsonl` example (§4, Phase 4) has
a `"negative"` key in it that the real loader doesn't recognise at all.

---

## Step 3 — Decided how to grow the KG, and why the "obvious" way was wrong

To train and evaluate anything, 10 materials isn't enough (no held-out set, no per-class
negatives). The natural fix is: pull more materials from the Materials Project API.

**The problem we found:** two of the five enrichment steps in `scripts/build_kg.py` —
`BattINFOMapper` (assigns cathode/anode/electrolyte/separator) and `StructureFamilyMapper`
(assigns which of the 9 crystal-structure-prototype classes a material belongs to, e.g. "layered
oxide", "spinel", "olivine") — decide those labels **by looking up the material's exact chemical
formula in a hand-written Python dictionary** covering only the ~22 materials your team has
individually verified. Any material pulled fresh from the API, with a formula not in that
dictionary, gets **no label** for either of those two things.

That matters because `StructureFamily` is exactly the label the ontology's own documentation
names as "the intended conditioning vocabulary for hyperbolic (OnT) embedding" — it's the good,
fine-grained "is-a" hierarchy we want OnT to learn. Without it, every new material would only be
typed as the generic top-level "substance" class, which (as flagged earlier) teaches the model
nothing, since *every* material is a substance.

**Decision (confirmed with you):** extend `StructureFamilyMapper` with a second, rule-based tier
that fires only when the hand-curated lookup misses. `BattINFOMapper` already *had* this two-tier
pattern (curated lookup, then a composition-based fallback already used in the existing 10-material
KG — e.g. NaMnO2's role comes from that fallback, not the curated table) — we followed the same
shape rather than inventing a new pattern.

### How the new structure-family rules work (plain language)

Each of the 9 structure "prototypes" is, physically, a specific *ratio of atoms* arranged with a
specific *symmetry* (space group — a number crystallographers assign to describe exactly how a
crystal's pattern repeats). Both pieces are already visible in this codebase's own curated
examples (e.g. the code already says LiFePO4 is "Pnma (#62) olivine-type phosphate"). We
generalised that pattern instead of guessing from element lists:

| Family | Defining ratio | Defining space group(s) | How sure are we? |
|---|---|---|---|
| Spinel | O : cation ≈ 4:3 (AB₂O₄) | #227 (Fd-3m) | High — ratio *and* symmetry both required |
| Olivine | metal : phosphorus ≈ 1:1 | #62 (Pnma) | High |
| Layered oxide | alkali:metal:O ≈ 1:1:2 | #166 or #12 | High |
| Rock salt | alkali:metal:O ≈ 1:1:2 | #225 (cubic) | High |
| Perovskite | O : cation ≈ 3:2 (ABO₃) | #221/#167/#140/#62 | Medium |
| NASICON | metal : phosphorus ≈ 2:3 | corroborating only | Medium |
| Garnet | contains alkali + lanthanide + (Zr/Nb/Ta) + O | corroborating only | Medium |
| LGPS-type | contains alkali + (Ge/Si/Sn) + P + S | corroborating only | Medium |
| Argyrodite | contains alkali + P + S + halogen | corroborating only | Medium |

The interesting case is **layered oxide vs. rock salt**: both have the *exact same* atom ratio
(1 alkali : 1 metal : 2 oxygen). The only thing that tells them apart is symmetry — layered oxide
has the metals sorted into orderly layers (rhombohedral or monoclinic symmetry), rock salt has
them jumbled together at random (cubic symmetry). This is precisely why the file's own original
docstring warns against classifying "from composition alone" — for this one pair, composition
genuinely isn't enough, and we only split them apart using the space group number pymatgen already
computes for every material (`SpacegroupAnalyzer`), never a guess.

**Every heuristic-tier label is marked as such.** The RDF `rdfs:comment` on each classified crystal
says either `"Curated benchmark: ..."` (a human individually checked it, matches Materials
Project) or `"Heuristic (space-group + stoichiometry match): ..."` (a rule matched, nobody looked
at it individually). If nothing matches, the material gets **no** structure-family label at all —
we never force a guess onto ambiguous data. Code:
[`pipeline/processing/structure_family_mapper.py`](../../pipeline/processing/structure_family_mapper.py)
(in the main `battGPT` repo, not this one — that's where the ontology-population pipeline lives).

## Step 4 — Tested the classifier, found and fixed a real bug, then found a real MP data quirk

**Unit tests first.** Before touching real data we ran 14 synthetic test cases (a `MaterialRecord`
with a made-up composition + space group, checked against the expected label) through the new
code. Three failed: the layered-oxide / rock-salt branch. The bug was arithmetic — for one alkali
atom + one metal atom + two oxygens, the ratio of oxygen to total cations is `2 / (1+1) = 1.0`, and
the code had `2.0` written instead. Fixed, re-ran, all 14 pass, plus a regression check that the
original 12 curated formulas still classify exactly as before (unaffected by the new code).

**Then live data, and a second, more interesting problem.** We picked two real battery-relevant
compounds the classifier had never seen (`LiCoPO4` — textbook olivine; `LiTi2O4` — textbook spinel)
and fetched them from the live Materials Project API. Both initially came back **unclassified**.

The reason isn't a classifier bug — it's about *which* Materials Project entry we used. A single
formula like `LiCoPO4` has **20 different entries** in Materials Project, one per DFT-computed
polymorph (different atomic arrangement, same formula). We were picking the one with the lowest
computed energy — which turned out to be a low-symmetry, purely computational structure
(`theoretical=True`, space group `Cc`), not the real, experimentally-known olivine structure.

The fix: Materials Project tags each entry with `theoretical` — `False` means the structure matches
a real measurement in an experimental database (ICSD), not just a DFT relaxation. Battery cathode
materials are very often a few meV/atom *above* MP's computed 0-Kelvin energy minimum (that's
normal — the true lowest-energy arrangement at absolute zero isn't always what forms and stays
stable at room temperature), so picking "lowest energy" alone can walk right past the real material
toward a synthetic DFT artifact. We now pick, in order: (1) on the hull (`is_stable=True`), else
(2) the lowest-energy entry that's experimentally verified (`theoretical=False`), else (3) lowest
energy overall, else (4) whatever comes back. With that fix, both compounds classify correctly:
`LiCoPO4` → olivine (Pnma, #62, the real ICSD-matched entry), `LiTi2O4` → spinel (Fd-3m, #227, its
one stable entry). This refines the original design doc's simpler rule (§10.1: "prefer `isStable`,
else lowest energy above hull, else first") — same idea, one more tier, empirically motivated.

## Step 5 — Found a much better way to search, then a duplication bug, then ran the population

**First attempt at search, and why we changed it.** The first version searched Materials Project
by *element set* — "give me every compound containing lithium, cobalt, and oxygen." That pulls
back the **entire Li-Co-O phase diagram**: LiCoO₂ (the one we want), but also Li₂CoO₃, LiCo₂O₄,
Co₃O₄, and every other stoichiometry that phase diagram happens to contain. Only about 18% of what
came back matched any of our 9 structure-family ratios — not because the classifier was wrong, but
because we were asking a question one level too broad.

**The fix:** Materials Project can also be searched by *shape* — a "1 atom : 1 atom : 2 atoms"
ratio pattern, independent of which actual elements fill those slots (it calls this an "anonymous
formula", e.g. `ABC2`). We found the exact pattern string for each of our 9 families by asking MP
what pattern our own curated examples already use (`LiCoO2` → `ABC2`, `LiMn2O4` → `AB2C4`,
`LiFePO4` → `ABCD4`, `Na3V2(PO4)3` → `A2B3C3D12`, ...) instead of guessing the notation. Combining
"this exact ratio" with "must contain lithium/sodium and oxygen" gets almost only compounds that
are *candidates* for that family in one search — cutting the total number of searches from ~58 to
13, and roughly doubling the useful fraction of hits. The garnet search stayed low-yield even so
(194 hits, ~0 real garnets) because a stuffed-garnet ratio without also requiring the specific
lanthanide+zirconium chemistry pulls in unrelated compounds that just happen to share the ratio —
the classifier correctly rejects those (no lanthanide, no garnet label), which is working as
intended, not a search failure.

**A real duplication bug, caught before it reached the KG.** Ten of the newly found formulas
turned out to already be in our hand-curated set — but the search sometimes picked a *different*
Materials Project entry for the same formula (e.g. curated `LiMn2O4` is `mp-22584`; the search's
own polymorph-selection independently landed on `mp-1272804`, a different structure with the same
formula). Left unfixed, the KG would have had two separate "LiMn2O4" materials under two different
URIs, silently duplicating a material we'd already verified by hand. Fixed by checking every new
candidate's formula against the curated set before adding it, and dropping it if already covered —
we always keep the hand-verified id, never a second one.

**The final population run.** `scripts/populate_kg_ont.py` (in the `battGPT` repo) ties this
together: run the searches, classify each candidate, always keep the curated 22, add every newly
*classified* material, then fill up to the cap with the rest (closest-to-stable first), and run
each through the same five enrichment steps `scripts/build_kg.py` already uses (Pymatgen structure
+ bonding, SMACT chemical sanity check, BattINFO role, structure family, electrochemistry) before
building, validating, and exporting the graph. Nothing about the existing pipeline changed — this
script only decides *which* material_ids to feed it.

**Results.** The run ingested all 250 selected materials successfully (0 failures), built
325,138 RDF triples (that includes the ~61,600-triple EMMO background closure every export
carries so the file is readable standalone — the material-specific content is ~263,500 triples),
and **passed the ontology's own validator with 0 errors and 0 warnings**. Output:
`output/battgpt_kg_ont/` in the `battGPT` repo (not committed there — same as the existing
`battgpt_kg`/`battgpt_kg_cathodes` outputs, it's regenerable from `scripts/populate_kg_ont.py`
and would add >100MB to that repo for no reason).

| | Before (curated only) | After this run |
|---|---|---|
| Total materials | 22 | **250** |
| With a `StructureFamily` label | 12 | **55** |
| With a `belongsToElectrode` battery role | ~10 | **105** |

Structure-family breakdown (55 total — LayeredOxide 16, NASICON 14, Spinel 9, Olivine 8,
Perovskite 3, Argyrodite 3, Garnet 1, LGPS-type 1): the ratio-pattern searches were most
productive for the oxide and phosphate families (plenty of real candidates share those ratios),
thinnest for garnet and LGPS-type (those really are rare, narrow chemistries — 1 example of each
beyond the curated set is an honest reflection of how few real compounds fit that recipe, not a
search failure). We verified one heuristically-classified material by hand,
[`mp-5670`](https://materialsproject.org/materials/mp-5670) (LiTi₂O₄), by reading its actual
exported RDF: correctly typed `chsub:Substance`, correctly given `NegativeElectrodeRole` (from the
*existing*, untouched battery-role heuristic — Ti+O anode rule), correctly given
`SpinelStructureIndividual` with the comment *"O:cation ratio 1.33 matches the spinel AB2O4
framework (~1.33) and space group #227 (Fd-3m)"* — exactly the reasoning we designed, visible
directly in the graph for anyone to check.

The other 195 materials carry no structure-family label — real chemistry, real crystal/site/bond
data, real DFT properties, just typed at the generic `chsub:Substance` level because no rule
matched their ratio+symmetry combination. That's the honest outcome, not a shortfall to fix: we
chose not to guess (Step 3's whole point), and 195 "just substances" is exactly what "don't guess"
looks like at this scale.

## Step 7 — Built the extractor: KG → `entities.json`

[`abox/extract.py`](../abox/extract.py) reads `battery_kg.ttl` once with `rdflib` and writes a
plain, structured `entities.json`: one section per entity type (materials, crystals, unit cells,
sites, species, elements, space groups, crystal systems, battery cells), each keyed by the short
id the KG's own URIs already use (e.g. `material/mp-5670`), with every cross-reference (a
material's crystal, a site's species, a species' element, ...) resolved to another key in the same
file — so the next stage never has to touch RDF again, just follow plain dictionary lookups.

**Two deliberate deviations from `ONT_ABOX_EXTENSION.md`'s Phase 1**, both explained inline in the
script's own docstring, not just here:
- The spec put this script inside the vendored `OnT/` checkout. We didn't — `OnT/` is a
  gitignored, third-party clone (Step 1); our own code has no reason to live inside it, where it
  would never even be committed. It lives in `K-Ont/abox/` instead.
- The spec worried about streaming a 9.6M-line TTL "block-wise" because that's too big to load
  directly. Our real KG is 325K triples / 21MB — `rdflib.Graph().parse()` loads the whole thing in
  about 9 seconds, no streaming needed. (If the KG grows enough that this stops being true, *that*
  future point is when to revisit it — not now, speculatively.)

**Read the output by eye**, per the spec's own advice, rather than trusting the row counts alone —
walked one material (`mp-5670`, LiTi₂O₄) all the way down: material → its crystal → its unit cell →
one of its sites → that site's species → that species' element → the crystal's space group. Every
link resolved correctly, values match what we already hand-verified in the raw RDF back in Step 6.

**That check caught two real things:**

1. **A labelling bug, same shape as one already known.** Coordination-geometry individuals are
   named `"TetrahedralGeometryIndividual"` in the ontology itself — same `...Individual` suffix
   convention as the `StructureFamily`/`BatteryRole` individuals we already had to strip a suffix
   from. First pass forgot to do it here too. Fixed the same way, all three now read cleanly
   ("Tetrahedral", "SpinelStructure", "PositiveElectrode") instead of with the suffix attached.

2. **A real, pre-existing data-quality issue in Materials Project itself — not our bug, but worth
   knowing about before it reaches the numeric channel.** `mp-5670`'s `bulk_modulus` came back as
   **−4729.5 GPa**. Real bulk moduli are positive and, for even the stiffest known solids (diamond),
   don't exceed ~450 GPa. We checked the *raw* Materials Project API response directly (not our
   pipeline's transform of it) — it really does say `{'voigt': -9607, 'reuss': 148, 'vrh': -4729.5}`.
   This is a known MP phenomenon: for some materials the elastic-tensor fit is numerically
   ill-conditioned (often high-symmetry or soft-phonon materials), so the Voigt average comes out
   badly wrong while the Reuss average looks fine, and the VRH value we store is their mean —
   wrong in, wrong out. We scanned all 250 materials for implausible values across every property:
   band gap and energy-above-hull (the two properties battery relevance actually turns on) are
   **completely clean across all 250** — this only affects the elastic-property columns
   (`bulk_modulus`, `shear_modulus`, `universal_anisotropy`, `poisson_ratio`), and only on
   **6 of 250 materials** (`mp-5670`, `mp-25385`, `mp-48`, `mp-861667`, `mp-985591`, `mp-985592`).
   Noted for the numeric-scaling stage (not fixed here — the extractor's job is to report what's
   really in the KG, not to editorialize it): those four columns need an outlier
   guard (e.g. drop-if-out-of-physical-range) before computing a column's mean/std, or six bad
   values will drag the whole column's scale off for every other material too.

## Step 8 — Built the verbalizer: `entities.json` → V(a) sentences, two variants

[`abox/verbalize.py`](../abox/verbalize.py) turns each material, crystal, and element into a
labelled-field English sentence, in the two variants we agreed on:

- **`full`** — every field, including 3D geometry (lattice, volume, density, a compact per-element
  site count like `Sites: 28 (Li:4, P:4, O:16, Fe:4)` instead of listing all 28, mostly-repeated,
  symbols one by one).
- **`no_geometry`** — the same sentence with the geometry block removed entirely (not just the
  numeric side-channel, which doesn't exist yet — the sentence itself never mentions it).

**What stays in *both* variants, and why:** formula, chemical system, structure family, battery
role, metallic/stable flags, band gap, formation energy, energy above hull, Fermi energy, total
magnetization, bulk/shear modulus, Poisson ratio, open-circuit voltage, specific capacity, space
group, crystal system. Space group and crystal system are symmetry *labels*, not coordinates —
CrystaLLM's own prompt format already accepts a target space group directly
(`bin/make_prompt_file.py --spacegroup`), so stating it in the sentence isn't handing over anything
CrystaLLM couldn't already be told. Bond distances are left out of *both* variants outright — some
crystals carry ~80 bonds (Step 7), and the spec itself says to omit a bond list when it would be
long rather than force it in.

**The elastic-modulus outlier guard from Step 7 is applied here too, and we watched it work**:
`mp-5670`'s bulk/shear modulus (the −4729.5 GPa one) are silently absent from its sentence, exactly
as designed — no "Bulk modulus: -4729.5 GPa" line ever gets written, in either variant.

**Crystals borrow their property-tier facts from the owning material** (band gap, formation
energy only — a *smaller* set than the material's own sentence, just enough to tell crystals apart
for the `hasStructure` ranking task without turning V(crystal) into a full restatement of
V(material), which the original caveat about "the material-to-crystal link being too easy" already
flagged as a risk to control).

**Another doc-staleness catch**: `ONT_ABOX_EXTENSION.md`'s own element template (§7) includes
"Atomic number: 3" — checked the ontology directly and `hasAtomicNumber` exists as a predicate
(inherited from the EMMO chemical-substance import) but the population pipeline never actually
writes it onto any element individual in the real KG. We verbalize elements from the 6 fields that
really are there (group, period, electronegativity, valence electrons, atomic mass, covalent
radius) rather than inventing the seventh.

**Checked against OnT's real token budget, not assumed.** Downloaded the actual
`sentence-transformers/all-MiniLM-L12-v2` tokenizer and measured every one of the 1,075
verbalizations produced (250 materials × 2 variants, 250 crystals × 2 variants, 75 elements).
Zero go over 256 tokens; the longest is a material `full` sentence at 245/256 (a NASICON formula
with a long chemical system name eating extra tokens for the parentheses). One gotcha worth
flagging for whoever runs training later: the tokenizer's *own* bundled config truncates at 128 by
default — OnT only gets the full 256 because `ont/hit.py` explicitly re-wraps it with
`max_seq_length=256`. Construct the tokenizer some other way (e.g. testing it standalone) and it
will silently cut sentences off a third of the way through instead.

## Step 9 — Built the numeric module: the float side-channel `x`

[`abox/numeric.py`](../abox/numeric.py) builds the real-number vector `x` that gets glued onto
OnT's text encoding *after* training (`z = concat(v, x)` — not yet; that's the export step, once
OnT is actually trained). This step only produces `x` itself: raw values, z-scored values, and the
scaler (mean/std per column) that produced them, in the same `full` / `no_geometry` variants as the
verbalizer, sharing the same PROPERTY-vs-GEOMETRY split.

**The missing-data rule is measured, not asserted.** The spec (§8.2) says: a column missing on
over half the population gets *dropped* entirely (not zero-filled — a linear projection can't
tell "really zero" from "we don't know," so a mostly-missing column filled with 0 would look like
a real, confident low value to everything downstream); a column missing on under half keeps a
companion 0/1 "was this real" flag instead. Rather than hand-declare which columns fail that test
from what we already knew from Step 7's presence scan, the code *measures* each candidate column's
real missing fraction against the actual 250 materials and decides from that — so this keeps
working correctly if the underlying data's coverage ever changes, instead of silently going stale.

Measured and dropped: `bulk_modulus` (77% missing), `shear_modulus` (78%), `poisson_ratio` (78%),
`open_circuit_voltage` (96%), `specific_capacity` (96%). Measured and kept-with-a-mask:
`is_theoretical` (6% missing — mostly present, gets a companion `is_theoretical_known` column).
Everything else (band gap, formation energy, energy above hull, Fermi energy, magnetization,
metallic/stable/gap-direct flags, and — `full` variant only — the full lattice/volume/density/site
count) is 0% missing across all 250 and kept outright. Final column count: **19 for `full`, 10 for
`no_geometry`**.

**The two dropped-for-being-96%-missing columns are exactly the two values this project cares
about most** (open-circuit voltage, specific capacity — real electrode data, not computed DFT
properties). Applying the spec's own rule honestly means they can't sit in the main, dense `x`
vector next to columns that are 100% real for every material — but throwing them away entirely
felt like the wrong call given why we're building this at all. They're written to a **separate**
file, [`battery_cell_features.json`](../abox/numeric.py) — the same 10 materials that have real
electrode data (Step 1: only the original cathode test set does; the live Materials Project
ingestion path this population run used never fetches insertion-electrode data), openly sparse,
not pretending to be anything else. Whichever future step builds CrystaLLM's export can decide
whether/how to use it — this module's job was to report what's really there, not make that call.

**Verified by hand, not just by the log lines.** Picked `mp-5670` (the material whose bulk/shear
modulus we already know are garbage — Step 7) and printed its entire 19-value vector: those two
columns are simply absent, exactly as designed. Picked one of the 16 materials genuinely missing
`is_theoretical` (`mp-1143`) and confirmed its `is_theoretical` reads `0.0` *and*
`is_theoretical_known` reads `0.0` — the mask correctly says "don't trust this one," rather than
silently agreeing with the 234 materials that really are `0.0` (not theoretical). Recomputed one
column's mean and standard deviation independently (plain Python, not reusing the module's own
math) and it matched the scaler's stored values exactly. Checked for `NaN`/`inf` across all 500
material x variant vectors (250 materials x 2 variants): zero.

**One placeholder, flagged for later, not hidden:** the scaler is fit on all 250 materials, because
we don't have a train/test split yet — that needs more materials than we're confident classifying
today, and is a Phase 5 concern (evaluation), not this step's. The `Scaler` class takes an explicit
list of which material ids to fit on, so switching to a real train-only split later is a one-line
change, not a redesign — but it *is* currently fit on everything, and that's worth remembering
before trusting any number this scaler produces as if it came from a proper train/test split.

## Step 10 — Built the row generator: verbalizations → the actual JSONL rows OnT reads

[`abox/rows.py`](../abox/rows.py) turns `entities.json` + the verbalizations into
`train_abox_type_*.jsonl` (hierarchy rows) and `train_abox_exist_*.jsonl` (relation rows), in the
real schema from Step 2 — `{child, parent, negative}` with one row per negative, `{Concept, role,
con}` with no negative field at all.

**A modeling question we had to answer correctly before writing any code, not after**: is
`hasStructureFamily` (crystal → e.g. "olivine") a *type* fact or a *relation*? Checked
`battgpt.ttl` directly rather than going with the materials-science instinct to call a material
"an olivine" the way you'd call it "a substance." Both `hasStructureFamily` and
`belongsToElectrode` are declared `owl:ObjectProperty` — relations between two individuals (a
crystal and a canonical family individual; a material and a canonical role individual) — not
`rdf:type` assertions. So there is genuinely only **one** type/hierarchy fact per entity in this
whole KG (`material rdf:type Substance`, `crystal rdf:type CrystalStructure`, `element rdf:type
ChemicalElement`); structure family and battery role are both **exist rows**, same shape as
`hasStructure`, not type rows. Getting this backwards would have meant asking OnT's hierarchy loss
to learn something the ontology never actually asserts.

**Hard negatives for `hasStructure`, implemented the way the real code allows, not the way that
would be simplest to imagine.** `train_exist.jsonl` rows have no negative field (Step 2) — the
exist loss borrows its negatives from whichever `train.jsonl` *batch* happens to be running
concurrently at that training step, a loose statistical pairing we can't directly control from the
data side. The lever that *does* exist: raise how often a genuinely confusable crystal shows up as
a *negative value* somewhere in `train.jsonl`, so it has more chances to be borrowed. Every
material now gets one extra type row whose parent is (truthfully) `"substance"` and whose negative
is a hard-negative crystal — same chemical system if one exists elsewhere in the KG, else same
space group, else any other crystal — instead of an abstract label like `"crystal structure"`. No
new loss pathway invented, just a harder value in a slot that already existed. Checked on the
tracked example: `mp-5670` (LiTi₂O₄)'s hard negative came back as `mp-38280` (LiTiO₂) — same Li-O-Ti
chemical system, genuinely confusable, exactly the intended case.

**Read the actual output by eye and found a real bug**: the two canonical individuals whose
readable names carry their own internal casing (`"NASICON"`, `"LGPS-type"`) came out as `"Nasicon
structure family"` and `"Lgps-type structure family"` — a stray `.capitalize()` call was
lower-casing everything after the first letter. Fixed by dropping the standalone-capitalized-phrase
attempt entirely and using the same `"Label: value"` shape as every other sentence in the
verbalizer (`"Structure family: NASICON"`), which sidesteps the casing question rather than trying
to get it right through capitalization logic.

**A verification false alarm, also worth logging** (the point of reading output isn't to only
report the real bugs): a first check for self-referential hard negatives — a material's own
crystal accidentally picked as its "negative" — using naive string-splitting on the sentence text
flagged 7 materials as broken. Turned out to be a bug in the *check*, not the generator: several
formulas contain their own parentheses (`Na3V2(PO4)3`), which broke a `.split("(")` call looking
for the id in the wrong place. Re-checked directly against `entities.json` (material_project_id
fields, no string-parsing of rendered sentences) instead: **0/250 real self-references.**

**Row counts** (both variants, since `full` and `no_geometry` only differ in sentence content, not
row structure): **3,125 type rows**, **402 exist rows** (250 `hasStructure` + 55
`hasStructureFamily` + 97 `belongsToElectrode`) — comfortably in the doc's own "thousands of
training rows, not one row per triple" target (§9). Type rows outnumber exist rows roughly 8:1,
mostly "what kind of thing is this" rows that are individually easy to learn (a crystal is
obviously not a chemical element) — that skew is exactly the kind of number the design doc's Phase
5 count-logging step exists to examine before training, not something to silently correct here by
guessing a better ratio.

**Scope, stated plainly in the output filenames**: these are `train_abox_type_*` /
`train_abox_exist_*`, not `train.jsonl` — this is the ABox half only. Merging in TBox
class-hierarchy rows and TBox oversampling (design doc Phases 3–4) needs DeepOnto, the ontology's
OWL API, and a small extracted schema file, none of which exist in this repo yet.

## Step 11 — Built the tiny TBox schema OWL

[`tbox/build_schema.py`](../tbox/build_schema.py) generates `data/battgpt_tbox.owl`: the small,
self-contained class/property file OnT's own `prepare_ontology_data()` (in the vendored `OnT/`
checkout — this step runs OnT's real code, we don't reimplement DeepOnto verbalization ourselves)
reads via DeepOnto. 23 classes, 3 object properties, 19 `subClassOf` axioms, **zero
`owl:imports`**, 82 triples total.

**Why zero imports isn't just a size preference — checked what actually happens if you don't
follow it.** Read the real code (`OnT/ont/data/prepare.py`,
`ELNormalizedData.create_dataset`): `for ont_in_closure in ont.owl_onto.getImportsClosure():
axioms.extend(...)`. It walks *every* axiom in the full imports closure, not just the file it's
handed. One `owl:imports` pointing at even one of `battgpt.ttl`'s own imports (EMMO alone is tens
of thousands of axioms) means DeepOnto verbalizes and OnT tries to train on all of it. There's no
partial-import option here — the only way to keep this tiny is to import nothing, exactly the
design doc's own instruction (pitfall #1), now understood from the code, not just followed on
faith. `build_schema.py` asserts this at the end of every run (`assert not imports`) rather than
just hoping it stays true.

**Reused the real IRIs the ABox already types things with**, checked directly with rdflib against
`battgpt.ttl` (queried the actual `rdfs:subClassOf`/`rdfs:domain`/`rdfs:range`/`rdfs:label` triples
rather than recalling them from memory) — so a class in this tiny file and an `rdf:type` in the
KG provably refer to the same concept. Two classes needed a label added here that they don't carry
in `battgpt.ttl` itself (`ChemicalSubstance`/`ChemicalElement`'s real EMMO labels live in the EMMO
import we're deliberately not pulling in) — given `"substance"` and `"chemical element"`, matching
exactly what `verbalize.py` already calls them, so the TBox and ABox sides agree on the words.

**A second thing only the real code, not the design doc, reveals**: `create_dataset` only ever
processes `SubClassOf` and `EquivalentClasses` axioms. `battgpt.ttl`'s `hasStructure` /
`hasStructureFamily` / `belongsToElectrode` are plain `rdfs:domain`/`rdfs:range` declarations
(`ObjectPropertyDomain`/`ObjectPropertyRange` axioms) — a completely different axiom type the code
never looks at. Left as-is, none of our three relations would produce a single training row,
silently. Fixed by synthesizing an actual existential-restriction `SubClassOf` axiom for each one
(`ChemicalSubstance ⊑ ∃hasStructure.CrystalStructure`, etc.) — this is what turns a relation into
something DeepOnto's verbalizer and OnT's nf3 extraction can actually see.

**One deliberate simplification, caught by reading the extraction code closely enough to see the
constraint, not by trial and error**: `belongsToElectrode`'s *real* range in `battgpt.ttl` is
`owl:unionOf(NegativeElectrodeRole, PositiveElectrodeRole)` — a complex class expression.
`create_dataset`'s nf3 handling explicitly requires the filler to be a plain named class
(`if parent["class"]["type"] != "IRI": return  # Skip if filler is complex`) — so using the real
union would parse fine, verbalize fine, and then get **silently dropped** at the last step, the
exact kind of quiet data loss this whole project has been trying to catch before it happens rather
than after. Used `battgpt:BatteryRole` (the atomic ancestor both roles belong to) as the filler
instead — broader than the true range (it also nominally covers Electrolyte/Separator, which
`belongsToElectrode` can never really point at), but the only way to get any training signal out
of the relation at all under this real constraint. Written down here and in the script's own
docstring, not left implicit.

**Verified**: the file round-trips cleanly back through `rdflib.Graph().parse()` (82 triples both
ways), and every class/property/axiom count matches what was hand-derived from the real ontology
query beforehand — 23 = 2 EMMO anchors + 3 bare battgpt classes + 4 StructureFamily tiers + 9
leaves + 5 BatteryRole tiers; 19 `subClassOf` = 16 hierarchy + 3 synthesized existential.

## Step 12 — Got DeepOnto actually running, and read its real output

**The install, honestly.** `deeponto` needed real, heavy dependencies to import at all — not
optional extras, hard requirements: `torch`, `geoopt` (OnT's own package, for the Poincaré ball —
turns out importing *anything* under `ont.*` triggers `OnT/ont/__init__.py`'s eager import chain,
`ont.model` → `ont.hit` → `geoopt` + `sentence_transformers`, even though all we wanted was the
tiny `ont.data.prepare` submodule), `sentence_transformers`, and a spaCy English model
(`en_core_web_sm`) that `deeponto`'s own verbalizer loads internally. The spaCy model's
auto-download printed "✔ Download and installation successful" and then immediately failed to
load in the same run — checked `pip show en-core-web-sm` directly afterward and it genuinely
wasn't installed (a real failure, not an in-process caching illusion); fixed by installing the
exact wheel URL from the log directly. K-Ont's `.venv` went from ~65MB (rdflib + tokenizers) to
about 2GB. Every one of these is now in `requirements.txt`, one line each, so the exact
install sequence is reproducible rather than something only this session's history remembers.

**Then it worked, and the JVM genuinely starts** (`8g maximum memory allocated to JVM. JVM
started successfully.`) — Java 23 on this machine, found automatically, no `JAVA_HOME` needed.
[`tbox/prepare.py`](../tbox/prepare.py) calls `OnT/ont/data/prepare.py`'s own
`prepare_ontology_data()` directly, unmodified — every number it produced matched what we'd
hand-derived from the schema file before running anything: **16 nf1 (hierarchy) + 3 nf3
(existential) axioms, 23 concepts, 3 roles** — exactly the counts from Step 11.

**First real output was wrong, and reading it caught why.** `concept_names.json` came back as raw
`"ArgyroditeStructure"`, `"hasStructureFamily"` — un-split CamelCase, not English. Root cause:
`build_schema.py` had copied `battgpt.ttl`'s own real label convention (verified earlier: the
ontology genuinely does label its classes with their exact CamelCase name, e.g. `rdfs:label
"StructureFamily"@en`) — faithful to the source, but DeepOnto's verbalizer uses whatever label it's
given *verbatim*. OnT's own `prepare.py` ships a `camel_case_to_spaced()` helper for exactly this
situation, but only invokes it as an all-or-nothing fallback when the *entire* vocabulary is empty
— providing labels for even a couple of classes (which we needed to, for the two EMMO anchor
classes whose real labels live in an import we're not pulling in) would have disabled that
fallback for everything else too. Fixed by computing the spaced label explicitly ourselves for
every class/property, copying the small helper function in rather than importing it (importing
from `ont.*` would mean this schema-building script needs the same torch/geoopt install as
training, for no reason). Re-ran: `"argyrodite structure"`, `"LGPS type structure"`, `"NASICON
structure"` — acronyms correctly preserved, same pattern already caught once in `abox/rows.py`'s
`.capitalize()` bug, now fixed at the source before it could repeat.

**Reading the real `train.jsonl` — not just the counts — surfaced two things the design doc never
mentions, because they only show up once real data exists to look at:**

1. **Every single row (19/19) carries all 10 negatives** `prepare.py` samples, and the loader
   (Step 2) keeps only the first. Confirms, on genuine TBox output this time rather than just our
   own ABox rows, that this waste is real and comes from OnT's own reference pipeline, not
   something specific to our data.
2. **Sampling negatives doesn't exclude the true answer, and our TBox is small enough that this
   matters.** `prepare.py` samples 10 negatives from *all* 23 concepts, without removing the one
   that's actually correct. With only 23 concepts total, that's a real collision risk: **7 of 19
   rows** (37%) contain the true parent somewhere in their own negative list, and **3 of 19**
   (16%) have it at *position 0* specifically — the one negative the loader actually uses. Those 3
   rows currently train on `d(child, parent) < d(child, parent)`, a margin-only constant with no
   useful gradient. This is a small-ontology effect specifically — the collision odds shrink fast
   as the concept count grows, so a large TBox wouldn't feel this the way our 23-concept one does.

Neither of these is fixed here — both point at `OnT/ont/data/load.py` (already flagged as
possibly needing a touch, back in the original design doc's own file list) and are logged as a
concrete TODO before training, not silently worked around or silently left for someone else to
rediscover.

`data/battgpt_ont/` (the real generated output — `train.jsonl`, `train_exist.jsonl`,
`concept_names.json`, `role_names.json`, `val.json`, `role_inverse.json`, all a few KB) is
committed alongside the schema and the fix, as concrete evidence of what this step actually
produces, not just a description of it.

*(Pipeline status: extract → verbalize → numeric → rows (ABox) and build_schema → prepare (TBox)
are all built, run, and verified against real output. What's left before training: merging ABox +
TBox rows with TBox oversampling (design doc Phase 4b), deciding whether to patch the negative-
sampling/loader issues just found, and then an actual training run.)*

## Step 13 — Built the merge step, and reading real merged rows caught a worse bug than Step 12's

[`merge_datasets.py`](../merge_datasets.py) combines the ABox rows (Step 10) with the real TBox
rows (Step 12) into a complete, self-contained directory —
`data/battgpt_merged_{full,no_geometry}/` — with every file OnT's loader
(`load_local_dataset`) expects in one place: `train.jsonl`, `train_exist.jsonl`,
`train_conj.jsonl`, `val.json`, `concept_names.json`, `role_names.json`, `role_inverse.json`.

**Checked, not assumed, that the two sides actually speak the same vocabulary.** ABox type rows
use plain English like `"crystal structure"` as a parent/negative value — that string is only
meaningful if it's the *exact* string the real TBox (`concept_names.json`) verbalizes
`CrystalStructure` as. Ran the check before writing this script, not after: all 6 class labels and
3 role labels the ABox side uses are an exact match against the real, DeepOnto-generated
vocabulary — not by luck, but because both sides were written against the same "spaced, lowercase
English" convention from the start. `merge_datasets.py` re-runs this check on every call, so a
future change to either side that breaks the match fails loudly instead of silently producing two
unrelated embeddings for what should be one concept.

**Fixed the loader-truncation waste from Step 12** by fanning the real TBox rows out one-negative-
per-row here, the same treatment every ABox row already got in Step 10 — 19 raw rows (10 negatives
each) become up to 190 single-negative rows.

**Reading the fanned-out rows — not just re-deriving numbers from Step 12 — caught a second,
worse self-negative bug Step 12 missed entirely.** Step 12 only checked whether a row's sampled
negative equaled its true *parent*. A quick eyeball of three random fanned rows turned up
`{"child": "olivine structure", "parent": "polyanion structure family", "negative": ["olivine
structure"]}` — the negative equals the **child**, not the parent. That's a materially worse row
than the parent-collision case: `d(child, parent) < d(child, parent)` (the parent case) is merely
unsatisfiable-and-flat, contributing zero gradient once past its constant margin; `d(child, parent)
< d(child, child) = 0` (the child case) asks the model to make a distance smaller than zero — an
impossible target that keeps pushing on every step it's sampled, not just a wasted one. Checked how
common this actually is: **9 of 19 raw TBox rows** contain their own child somewhere in the sampled
negatives — more common than the parent case's 7/19 — because `prepare.py`'s negative sampling
draws from the full concept list without excluding *either* endpoint of the axiom, not just the
parent. `fan_out_and_filter_type_rows()` now drops a row if the negative matches **either**
endpoint; re-verified directly against the final merged file (not just the intermediate counts):
**zero** parent-self-negatives and **zero** child-self-negatives survive, in both variants.

**TBox oversampling**, computed from the real post-fix counts, per the design doc's ~1:1 target:
type rows need an **18x** repeat (174 fanned TBox rows → 3,132, against 3,125 ABox rows); exist
rows need **134x** (3 TBox facts → 402, against 402 ABox rows). Both logged with an explicit
warning that they exceed the design doc's own "do not pick 50-100x in isolation" guidance — worth
saying plainly: this reflects how small our current TBox is (23 concepts, 3 relations) relative to
how many times each gets asserted across 250 materials, not a decision that a bigger repeat count
is the right fix. Growing the schema (more object properties in particular — we only ever
synthesized 3) would bring these ratios down more honestly than repeating the same 3 facts 134
times each.

**Final merged counts**: `train.jsonl` — 6,257 rows (3,125 ABox + 3,132 oversampled TBox);
`train_exist.jsonl` — 804 rows (402 + 402). Both variants share identical TBox content and row
counts, differing only in the ABox sentences' geometry content, exactly as designed.

Neither self-negative fix touches `OnT/ont/data/prepare.py` or `load.py` — both are transformations
this script applies on the way from the TBox's raw output into the merged file, so the vendored
OnT code stays completely unmodified while the actual training data it will read is clean.

*(Pipeline status: every stage the original spec called for — extract, verbalize, numeric, ABox
rows, TBox schema + prep, merge — is now built, run, and verified against real output.
`data/battgpt_merged_{full,no_geometry}/` is a complete directory `pipeline.fit()` could point at.
What's left: an actual training run, Phase 5/5b evaluation, export, and CrystaLLM wiring — none
started yet.)*

## Step 14 — Tried an actual training run, found a real device bug, and measured (not guessed) how
slow CPU really is

**First real attempt found a genuine bug, not a training problem.** Pointed `ont/pipeline.py`'s
`fit()` at the merged data and it crashed on the very first step: `RuntimeError: Passed CPU tensor
to MPS op`. Root cause, found by reading the actual code rather than guessing: `fit()` picks the
model's device with `torch.device("cuda" if torch.cuda.is_available() else "cpu")` — on this Mac
(no CUDA), that's `"cpu"`. But a few dozen lines later it also sets `use_cpu=False` on
`SentenceTransformerTrainingArguments`, and *that* flag makes HuggingFace's own Trainer
independently re-detect the device — which DOES check Apple's `mps` backend, and finds it. Two
different parts of the same function silently disagreed about which device to use, and the crash
was that disagreement meeting in the middle. Fixed both to derive from one shared decision (`cuda`
> `mps` > `cpu`), and added an explicit `device=` override to `fit()` for future debugging —
exactly the "TOUCH `OnT/ont/pipeline.py` # device" the original spec's own file list anticipated.

**Then MPS itself turned out to be broken for this codebase.** With the device disagreement fixed,
training correctly started on `mps` — and immediately hit `RuntimeError: MPS backend out of memory
(MPS allocated: 20.09 GiB...)` on the very first step, for a 33M-parameter model with batch size
64. That's a wildly disproportionate allocation, most likely from how the hyperbolic
(Poincaré-ball, `geoopt`) operations or the exist/conj loss's extra forward passes interact with
Apple's MPS memory allocator — a real rough edge in this reference implementation's MPS support,
not something worth chasing down today. Fell back to CPU, which is what the rest of this step
actually measured.

**`OnT/` is gitignored, so a code fix inside it needs a different home to survive a re-clone.**
Committed the fix locally inside `OnT/`'s own git history (it's a real clone, with its own `.git`,
separate from `K-Ont`'s), then exported that commit as a plain diff into
[`patches/ont_pipeline_device_fix.patch`](../patches/ont_pipeline_device_fix.patch) — a file `K-Ont`
*does* track. [`patches/README.md`](../patches/README.md) says to apply it right after cloning
`OnT/` fresh, before running anything.

**Measured real CPU training time — and the first estimate given for this (in chat, not logged
here as fact) was wrong, off by roughly 50–100x.** Reasoning from dataset size and model size alone
suggested sub-second steps; a real run showed **~85–115 seconds per training step** (four real
steps timed: 114.7s, 88.8s, 91.0s, 85.1s). With 98 steps for one epoch on this dataset, that's
**roughly 2.5 hours for a single epoch on CPU alone** — not the "few minutes" first guessed. The
gap is because a "step" here isn't one forward pass: the hierarchy loss, the existential-role loss,
and the conjunction loss each run their own encode passes through MiniLM-L12, plus the hyperbolic
manifold math on top, all on unaccelerated CPU matrix multiplication. Worth stating plainly: this
correction is exactly why this log tries to measure rather than estimate — the estimate given
first, before running anything, was confidently wrong.

**Decision: move training to a machine with a working GPU** (an RTX 4060 laptop) rather than
either waiting out multi-hour CPU epochs or debugging MPS's memory blowup further right now.
[`docs/GPU_SETUP.md`](GPU_SETUP.md) is the checklist for that move — prerequisites, cloning +
patching `OnT/`, installing the CUDA build of `torch` before the rest of `requirements.txt` (so pip
doesn't silently grab a CPU-only build), and — importantly — **copying the already-generated
`K-Ont/data/` directory over rather than regenerating it** (13MB total, small enough to just
transfer directly; none of extract/verbalize/numeric/rows/TBox-prep/merge depend on which machine
runs the *training*, so there's no reason to redo any of it).

*(Next entry: once on the GPU machine — verify CUDA is actually used, then a real training run,
Phase 5/5b evaluation, export, CrystaLLM wiring.)*

## Step 15 — Moved to the RTX 4060 laptop: ~35x faster than CPU, the "MPS bug" was really activation memory, and the first real training runs (2026-09-22/23)

Working through [`GPU_SETUP.md`](GPU_SETUP.md) in order, checking each step before the next.

**GPU and driver (setup step 1) — fine.** `nvidia-smi` shows the `RTX 4060 Laptop GPU` with 8 GB,
driver 610.62, CUDA 13.3. That's newer than the `cu121` example the checklist gives, so the torch
wheel has to come from whatever pytorch.org currently lists for this driver, not from that example.

**Prerequisites (setup step 2) — one mismatch.** Java (Temurin 25) and Git are fine. The only Python
on this machine is **3.13**, not the 3.11 the checklist asks for, and there's no `py` launcher to
pick another version. We didn't build the venv on 3.13 and hope `deeponto`/JPype/spaCy wheels
exist for it — that's the same kind of guess the checklist was written to avoid. Installed 3.11.9
per-user with `winget install --id Python.Python.3.11` (the official python.org installer), checked
it actually runs (`3.11.9`, 64-bit), and built the venv from that exact interpreter's path rather than
whatever `python` on PATH happens to resolve to (still 3.13).

**The data wasn't actually here yet, and checking the files caught it — the folder's existence
didn't.** `data/` existed, with `battgpt_merged_full/` and `battgpt_merged_no_geometry/` inside it,
so at a glance the transfer looked done. It wasn't: each merged directory held only
`merge_summary.json`, and `git ls-files data` showed that **every** file in `data/` was one git
already tracks. The whole folder was 111 KB, not the ~13 MB the checklist describes. So the folder
was only what `git clone` brings, and the gitignored training files (`train.jsonl`,
`train_exist.jsonl`, ...) had never been copied from the Mac. Deliberately **not** regenerated here
(per setup step 5 — none of that pipeline depends on the training machine); waited for the transfer.

**When the data did arrive (a zip), checked it against what was already here before copying
anything in.** 13.4 MB, 49 entries — matching the ~13 MB the checklist expects. Some files in the
zip were also already tracked by git (e.g. `merge_summary.json`), with *different* byte sizes (377
vs 391). Extracted to a scratch folder and compared every tracked file first: all 14 were identical
in content — the only difference was Windows line endings git adds on checkout here
(`core.autocrlf=true`). So only the 28 files git *doesn't* track were copied in (skipping the Mac's
`.DS_Store`), leaving tracked files alone and `git status` clean. Then re-verified the training
files themselves, not just the summary: `train.jsonl` 6,257 rows and `train_exist.jsonl` 804 in
both variants, **exactly** Step 13's counts, and a fresh re-scan of every type row found zero self-
negatives (Step 13's fix survived the trip).

**Cloned `OnT/` and applied the device patch (setup step 3) — applied cleanly.** The fresh clone is
at upstream `82ef384` ("Release ontology-transformer 0.1.7"). Before trusting the clean `git apply`,
checked that the patch was made against the same file, not just one close enough to apply: its
`index 1e24146..` line matches the blob hash of the freshly cloned `ont/pipeline.py`
(`git rev-parse HEAD:ont/pipeline.py` → `1e24146`), so the patch's base is identical to upstream
today. Read the applied diff by eye (the `device=` argument, the cuda > mps > cpu pick, and
`use_cpu` now following that same pick). Also checked that `Optional` — which the new argument's
type hint needs — is already imported (`pipeline.py` line 7), and that the patched file still
parses. `K-Ont`'s own `git status` stays clean, as it should, because `OnT/` is gitignored.

**CUDA torch, then the gate (setup step 4) — passed, and checked it stayed passed.** Checked which
CUDA builds of torch actually exist for Python 3.11 on Windows rather than copying the checklist's
`cu121` example (which tops out at torch 2.5.1): `cu130` and `cu132` both carry torch 2.14.0, and
this driver supports up to CUDA 13.3. Installed `torch 2.14.0+cu130`. `torch.cuda.is_available()`
→ `True`, device name `NVIDIA GeForce RTX 4060 Laptop GPU`, and — so "available" wasn't taken on
faith — a real 4096×4096 matmul ran on `cuda:0`. Then `pip install -r requirements.txt`, and
re-checked afterward: still `2.14.0+cu130`, still `True` (the exact failure the checklist's install
order exists to prevent — pip swapping in a CPU build — didn't happen). The spaCy model installed
from its wheel URL and actually loads (`spacy.load` check, not the log line). One thing noted for
later: this pulled **sentence-transformers 6.1.0 / transformers 5.17.0**, newer than OnT's own last
compatibility fix ("Sentence Transformers 5+"). That mattered twice below.

### First GPU run: out of memory — and the real reason the Mac's MPS run failed too

Before running anything, read `fit()` again to see how it treats `output_dir/data`: if `train.jsonl`,
`concept_names.json`, `role_names.json` and `val.json` all exist it reuses them, otherwise it runs
DeepOnto prep on the TBox alone — which would "train successfully" on 19 TBox axioms instead of our
merged data. The checklist's inline snippet also never configures logging, so `fit()`'s own
`"on device: ..."` line is silently dropped. Wrote [`train_ont.py`](../train_ont.py) instead: it
copies the merged files in (refusing to mix with a different dataset already there), turns logging
on, calls OnT's own `fit()` unmodified otherwise, and wraps the trainer's `training_step` with a
wall-clock timer taken after `cuda.synchronize()` (GPU work is asynchronous — without the sync you'd
time the kernel *launch*, not the work), writing every step's time and peak GPU memory to
`step_times.json`.

The log confirmed `Reusing existing training data` and `on device: cuda` — then step 1 died:
`CUDA out of memory ... 14.38 GiB is allocated by PyTorch` on an 8 GiB card. A 33M-parameter model
at batch 64. That's the same shape as the Mac's MPS failure (20 GiB on step 1, Step 14), on a
completely different backend — so Step 14's guess that it was an MPS rough edge, or the hyperbolic
math, was wrong. Something in this codebase asks for that much memory on *any* device.

**Found it by measuring, not guessing.** The traceback put the crash in the very first encode pass of
the hierarchy loss (`hit_loss.py:46`) — before the exist/conj losses even run, so not "extra forward
passes" either. A probe with the model built exactly as `fit()` builds it: max sequence length 256
(correct), SDPA attention (fine), and a real batch pads to **64 × 222 tokens** — our ABox sentences
are long (median material sentence ~200 tokens; OnT's usual class names are ~5). One 64-sentence
forward+backward pass alone peaks at **4.36 GiB** of activations in fp32. And one training step keeps
several of these alive at once until backward: `LogicalConstraintLoss.forward` encodes the negatives,
then the exist rows' Concept and con, then `hit_loss` encodes child, parent and *the negatives
again*. Several 4+ GiB passes → the ~14 GiB we saw. Plain transformer activation memory on long
sentences — nothing exotic.

**Fix: gradient checkpointing** (recompute activations during backward instead of storing them).
Chosen over the two obvious alternatives on purpose: a smaller batch changes the training itself
(the exist loss borrows its negatives from the concurrent batch — Step 2), and bf16 is a real risk
next to Poincaré-ball math near the boundary. Measured on one real batch before patching anything:

| | peak memory | fwd+bwd time |
|---|---|---|
| no checkpointing | 4.50 GiB | 0.441 s |
| gradient checkpointing | **0.89 GiB** | 0.560 s (+27%) |

— with the embeddings and the gradient norm (22.7173…) **identical to every printed digit**, so the
math is unchanged. Added as an opt-in `gradient_checkpointing=` argument on `fit()`. First attempt
used the Trainer's own `gradient_checkpointing=True` flag and crashed before step 1 — transformers
5.17's Trainer passes an `every_n_layers` argument sentence-transformers 6.1's wrapper doesn't accept.
Enabled it directly on the underlying HF encoder instead (exactly the call the probe measured), and
had `train_ont.py` read the state back off the live model at step 1 rather than trust the flag:
`HF gradient checkpointing active: True`, `model device cuda:0`.

**Then the run got through all 98 steps and crashed in the end-of-epoch eval**:
`module 'numpy' has no attribute 'trapz'` — removed in NumPy 2.4 (we have 2.4.6), renamed
`np.trapezoid` with the same arguments. One call site (`ont/evaluation/ranking.py:40`); fixed, and
checked `np.trapezoid` gives the right area on a known curve (0.75) before trusting it. Worth noting
only because it cost a full epoch: a crash at the very *end* of a run is the expensive kind, and the
rerun was the only way to test the eval → save path end to end.

### The measured number

Smoke run (`data/runs/smoke_full_minilm_b64_e1/`, checklist settings: `full` variant, 1 epoch,
batch 64, plain `all-MiniLM-L12-v2`): **median 2.54 s/step** (first 3.20, min 1.85), 98 steps in
4 min 8 s of training, **peak GPU memory 2.04 GiB**, exit 0, model saved. Against the Mac CPU's
measured 85–115 s/step, that's **~35–45x faster** — one epoch in ~4 minutes instead of ~2.5 hours.
Loss 14.56 at step 1 → 1.94 at step 90. Re-running with the same seed reproduced the loss exactly
(14.5607 at step 1, 1.9437 at step 90), so the timing and loss aren't one-off luck. Step times crept
up from ~2.2 s to ~2.5 s over the epoch, consistent with a laptop GPU warming up; not investigated
further.

### The real training runs (design spec Phase 5 settings)

The checklist's smoke settings aren't the plan. `ONT_ABOX_EXTENSION.md` Phase 5 says: base
`Hui97/OnT-MiniLM-L12-galen` if available, batch 16–32, 1–3 epochs, `existence_loss_kind=hit`
(already `fit()`'s default). Checked the galen model rather than assuming: it exists on the HF hub,
uses mean pooling (matching what `HierarchyTransformer.from_pretrained` builds), and its weights load
with **zero** missing/unexpected keys — worth checking directly, since that loader deliberately
hides the load report. Its embeddings differ clearly from plain MiniLM's, so the pretrained OnT
weights are really in play. (`fit()` starts the *role* model fresh either way; only the encoder is
pretrained.)

**One more thing that only shows up once you read the eval data**: `val.json` holds exactly **2
queries** (one nf1, one nf3, all TBox — `prepare.py` samples 10% of 19 axioms). With more than one
epoch, `fit()` reloads whichever epoch scored the best val MRR at the end — on 2 queries, that's a
coin flip deciding which model you get. Added `select_best_epoch=` to `fit()` (upstream default
unchanged) and ran with it off: the final model is the last epoch, deterministically. `best_lambda`
(the centripetal weight used at inference) still comes from those same 2 queries and came out 0.0 —
treat it as unvalidated.

Two runs, one per variant — **batch 32, 3 epochs, galen base, last epoch kept** (`train_ont.py`):

| | `full` | `no_geometry` |
|---|---|---|
| steps | 588 | 588 |
| median s/step | **1.257** | **0.693** |
| training time | 12 min 0 s | 6 min 55 s |
| peak GPU memory | 1.29 GiB | 0.99 GiB |
| loss, every 100 steps | 2.37 → 0.77 → 0.58 → 0.53 → 0.52 | 2.34 → 0.78 → 0.58 → 0.53 → 0.52 |

Galen starts at loss 7.99 (step 1) against plain MiniLM's 14.56 — the pretrained OnT start really
does help. `no_geometry` steps are ~45% faster simply because its sentences are shorter.

### Did training do anything sensible? (Phase 5 checks — training-set fit, NOT Phase 5b)

[`abox/phase5_checks.py`](../abox/phase5_checks.py) runs the spec's Phase 5 sanity checks on a
trained model *and* on the galen model it started from, using OnT's own `score_hierarchy`. **Every
number below is on materials that were also in training** — there's no held-out split yet (Step 9's
note) — so this is "did the training move things the right way", not generalization. Output:
`data/runs/*/phase5_checks.json`. `full` variant, before → after (`no_geometry` is within a couple of
points on everything):

- **Class names stayed distinct** (spec: `encode("substance") ≠ encode("crystal")`). Substance ↔
  crystal structure distance 8.4 → 15.2; the closest pair of any two of the 23 classes 4.9 → 8.6.
- **Materials now type as `substance`: 0% → 100%** (nearest class; before training, 218/250 sat
  nearest `crystal structure`). Elements 97% → 100%.
- **Crystals went *down*: 100% → 78.4%** — and reading *which* ones explained it. All 54 misses are
  crystals with a structure family, and **all 54 land on their own family's class** (a spinel crystal
  nearest `spinel structure`, etc.), zero on a wrong family. That's the `hasStructureFamily` exist
  rows pulling crystals toward their family — informative placement, but strictly the ontology says
  a crystal is `rdf:type CrystalStructure` and only *related to* a family individual (Step 10), so by
  the ontology's own letter these are typing misses. Logged as-is; not scored as a pass or a failure.
- **No crowding collapse** (spec pitfall #3). Materials sit at ~0.41 of the ball radius (not piled
  at the boundary); same-family pairs tightened (median distance 7.6 → 5.0), which is what the
  hierarchy loss should do, but no two materials collapsed — minimum nearest-neighbour distance 0.92.
- **Confusable pairs moved *apart***, the spec's `V(LiMgP) ≠ V(LiZnP)` check. Neither of those two
  formulas is in this KG, so the same-chemical-system pairs stood in (86 pairs; the Step 10 example
  LiTi₂O₄ / LiTiO₂: 4.4 → 8.6). Median 5.5 → 6.5, none collapsed.

**And a real problem with the `hasStructure` data, found by running the check on the *untrained*
model first.** Before any training at all, plain distance (no role, no fine-tuning) already matches
each material to its own crystal among all 250 with **H@1 = 0.988** (random: MRR 0.024). Read the
sentences to see why: **all 250 crystal sentences start with the same `LiTi2O4 (mp-5670)` identifier
as their material's sentence**, and repeat the band gap and formation energy too (Step 8's design —
"just enough to tell crystals apart"). So `hasStructure` can be solved by string overlap before
learning anything — exactly the "material-to-crystal link being too easy" risk Step 8 flagged,
now measured. After training it's 0.44 MRR via the learned role (0.34 without it), *below* the
untrained string-match — the typing losses pull the material and crystal clouds apart toward
`substance` and `crystal structure`. Neither number means anything about relation learning while the
leak is there. **This needs fixing before Phase 5b's hasStructure eval is worth running** (drop the
id/formula from V(crystal), or reword it), but that's a verbalizer change plus regenerating rows — a
design decision, deliberately not made here.

### What changed in the repo (not yet committed), and where the patch lives now

- [`patches/ont_gpu_training_fixes.patch`](../patches/ont_gpu_training_fixes.patch) — gradient
  checkpointing, `select_best_epoch`, `np.trapezoid`. It's a diff *on top of* the Step 14 device
  patch (committed the device fix inside `OnT/`'s own history first, as on the Mac, then diffed).
  Verified by applying both patches, in order, to a fresh worktree at upstream `82ef384`: the result
  matches the working files exactly. `patches/README.md` and `GPU_SETUP.md` updated to apply both.
- `train_ont.py`, `abox/phase5_checks.py`; `GPU_SETUP.md` step 6 now uses `train_ont.py` and records
  the measured number.
- `data/runs/<run>/step_times.json` + `phase5_checks.json` only — the models themselves (~0.9 GB per
  run, in `data/runs/*/final/`) are gitignored like every other generated artifact here.

*(Pipeline status: training works on the GPU, ~35x faster than CPU, and both variants are trained
and saved. Before Phase 5b / export: (1) a held-out material split — every check above is training
fit; (2) fix the `hasStructure` identifier leak in V(crystal); (3) the spec's type-loss ablation
(hierarchy vs. a plain class margin), not started; (4) a real `val.json` — 2 TBox queries can't
choose `best_lambda` or an epoch.)*

## Step 16 — Fixed the hasStructure leak in V(crystal) — and the honest number underneath it is bad (2026-09-23)

**Measured which lines were the leak before removing anything.** Step 15 found every crystal sentence
opening with its material's `LiTi2O4 (mp-5670)`. Reading `abox/verbalize.py` turned up four candidate
channels, not one: (1) that identifier line; (2) band gap + formation energy copied verbatim from the
material into the crystal; (3) the material sentence's own `Structure: Crystal structure of LiTi2O4`
line, pointing at its crystal; (4) in `full`, the material and its crystal carry the *same* `Lattice:` /
`Volume:` / `Sites:` lines. Removed each in turn and re-measured the untrained galen model's plain-
distance ranking of each material's crystal among all 250 (random MRR 0.024):

| change (cumulative) | `full` MRR / H@1 | `no_geometry` MRR / H@1 |
|---|---|---|
| current | 0.994 / 0.988 | 0.968 / 0.948 |
| − crystal identifier line | **0.221 / 0.120** | **0.059 / 0.020** |
| − copied band gap / formation energy | 0.270 / 0.160 | 0.100 / 0.064 |
| − material's `Structure:` pointer | 0.338 / 0.208 | 0.136 / 0.088 |
| − geometry from the material (full only) | 0.293 / 0.168 | — |

The identifier line *is* the leak — removing it alone takes H@1 from 99% to 12% / 2%. The other lines
barely move the untrained model (removing them even nudges MRR *up*, since less text dilutes the
shared structural lines). Decisions, made on what each line *is*, not only on what it measured:
- **Removed the identifier line** — pure bookkeeping, not chemistry.
- **Removed the copied band gap / formation energy** from V(crystal). They're the material's
  properties, not the crystal's (crystals carry none of their own, Step 7), and a 3-decimal formation
  energy is a near-unique fingerprint: the untrained model doesn't exploit it, but a fine-tuned one is
  exactly what could learn to string-match it.
- **Left the material sentence alone** (byte-identical to before, checked). Its `Structure:` line names
  only its own formula, which no longer appears on the crystal side, so it's no longer a leak; and
  keeping V(material) unchanged keeps the exported embeddings meaning the same thing.
- **Left `full`'s shared lattice line alone.** Materials carrying geometry is what the `full` variant
  *is*; it moved the untrained number only 0.34 → 0.29. `no_geometry`, which shares no such line, is
  the control for whether training learns to exploit it.

**Consequence, accepted on purpose:** a `no_geometry` crystal is now only its family, space group and
crystal system — **67 distinct sentences among 250 crystals**. That's the honest content of a crystal
with no geometry. The ceiling for ranking by symmetry alone is MRR **0.447** (computed: perfect on
symmetry, random within same-symmetry groups), not ~1.0.

**Which forced a second fix, in the hard-negative picker.** Step 10's picker falls back to "same space
group" — with symmetry-only sentences, that can pick a crystal whose sentence is *identical* to the
material's own crystal's, putting exactly the text the material is pulled toward in as its negative:
the same impossible target Step 13 removed from the TBox rows. `_find_hard_negative_crystal` now skips
any candidate whose sentence equals the material's own crystal's, at every tier. Checked on the
regenerated rows: **0** such rows in either variant.

**Regenerated** verbalize → rows → merge (entities.json unchanged — no KG or DeepOnto re-run; the
previous outputs are backed up in `data/backup_pre_leakfix_20260923/`, gitignored). Verified against
the backup: material sentences byte-identical; row counts identical (6,257 type / 804 exist per
variant); **0/250** crystal sentences naming their material's mp-id or copying band gap / formation
energy. A leak scan flagged 2 `full` crystals — read them: elemental Si and C, whose "formula" is just
the element symbol in their own `Sites: 2 (Si:2)` line, the same composition line every `full` crystal
carries. Structural content, not the identifier; not changed.

**Made the checks fair for duplicate sentences first.** `phase5_checks.py` counted only strictly-
better scores, so an exact tie (two identical `no_geometry` crystals → identical embeddings) always
went the true crystal's way. Ties now count as a random tie-break. Also added the references the spec
asks to beat — the symmetry-only ceiling, and a hard-negative ranking (true crystal vs only the
crystals of other materials in the same chemical system: 113 materials have one, and random ranking
inside those small groups already scores MRR **0.679**) — plus an `--abox-dir` option so older runs are
checked against the sentences they actually trained on, not today's. The tie fix reproduced the older
runs' numbers exactly (they had no ties).

**Retrained both variants** (Step 15's settings: galen, batch 32, 3 epochs, last epoch; `full` 10.2
min at 1.06 s/step, `no_geometry` 6.2 min at 0.62 s/step). Training-set fit, all materials:

| hasStructure MRR | untrained, plain | trained, via role | trained, hard-neg (random 0.679) |
|---|---|---|---|
| `full`, **leaky** (Step 15) | 0.994 | 0.435 | 0.860 |
| `full`, **leak fixed** | 0.270 | **0.062** | 0.787 |
| `no_geometry`, **leaky** | 0.968 | 0.357 | 0.870 |
| `no_geometry`, **leak fixed** | 0.052 | **0.171** | 0.940 |

Everything else held: materials typed `substance` 100%, crystals 78% (the same own-family pattern as
Step 15), no collapse, confusable pairs apart, loss curve essentially identical (2.37 → 0.52).

**The leak had been hiding a real failure: training doesn't learn hasStructure.** In `full`, the trained
role scores MRR 0.062 — barely above random, and *below* what the untrained model gets from plain
distance (0.270). Found why in the code, not by guessing: `LogicalConstraintLoss.exist_loss` takes its
negatives by randomly permuting `neg_samples` — the encoded `negative` column of the *concurrent
type-row batch* (Step 2). Measured what those are on our data: **96.0%** are short class labels
(`space group` ×773, `crystal system` ×701, `battery role` ×629, ...); only the 250 hard-negative rows
(4.0%) carry a crystal sentence. So a hasStructure row is almost never asked to prefer its own crystal
over *another crystal* — the one thing the relation needs — and while the leak was in, it never had to
be, because the text did it for free. (`no_geometry`'s 0.171 beats `full`'s but is still well under its
0.447 symmetry ceiling.)

## Step 17 — A held-out split, and in-batch negatives: hasStructure is learned, and it generalizes (2026-09-23)

Both follow from Step 16: there was no way to tell generalization from memorization, and the exist
loss had no crystal-vs-crystal contrast.

**Held-out split** — [`abox/split.py`](../abox/split.py) → [`data/split.json`](../data/split.json)
(committed: it defines what "held out" means). 20% of materials, fixed seed, stratified by structure
family (every family with ≥2 members contributes; garnet and LGPS-type have one member each and stay in
train — holding out the only example would test a family the ABox never showed the model, a different
question): **199 train / 51 held-out**. A material and its crystal always land on the same side.
`abox/rows.py --split` filters `entities` down to the train side *before* any row is built, so one
filter covers every place a held-out entity could appear — as a child, an exist Concept/con, and as
another material's hard-negative crystal (the picker only ever looks inside `entities`). Checked on the
output rather than trusted: **0** held-out material sentences and **0** held-out-only crystal
sentences in any training row. (In `no_geometry`, 25 held-out crystal *texts* also belong to some train
crystal — symmetry-only sentences, Step 16's consequence, not an identity leak.) Without `--split`,
`rows.py` output is byte-identical to before, and so is `merge_datasets.py`'s default output (both
gained optional directory arguments; checked with `cmp`). Split data: 5,174 type / 631 exist rows,
TBox oversampling recomputed from the smaller ABox counts (15x / 105x).

**In-batch negatives** — [`patches/ont_exist_inbatch_negatives.patch`](../patches/ont_exist_inbatch_negatives.patch),
opt-in `exist_in_batch_negatives=` on `fit()` (default off = upstream). Adds one term to the exist loss:
each exist row *i* whose filler is an instance sentence is contrasted against another row *j* of the
**same batch and same role** — `material_i` should sit nearer `∃hasStructure.crystal_i` than
`∃hasStructure.crystal_j`. The rules for *j*, each there for a reason:
- same role — so ∃r.D_j and ∃r.D_i share the rotation and only the filler differs;
- never a TBox class-name filler, on either side — `material ⊑ ∃hasStructure.crystal structure` is
  *true*, so it must never be a negative; TBox rows are left entirely to the upstream loss;
- never identical filler text — two identical `no_geometry` crystals, or two "Battery role: cathode"
  rows, would be the impossible target again;
- only the clustering (contrastive) part of the hierarchy loss, so the centripetal part isn't counted
  twice.

Unit-tested the selection on a hand-built batch covering every case (duplicate texts, a TBox row, two
roles) over 2,000 draws: **0** violations. The three patches, applied in order to a fresh upstream
`82ef384`, reproduce `OnT/` exactly. `train_ont.py` gained `--data-prefix` and `--in-batch-negs`; an
in-batch run also logs how many exist rows actually received a negative.

**The split baseline** — `full`, split data, *no* in-batch term (galen, batch 32, 3 epochs; 486 steps,
8.6 min at 1.06 s/step, peak 1.24 GiB; loss 2.33 → 0.76 → 0.56 → 0.53). `phase5_checks.py --split`
reports each side separately — the first numbers in this log on materials the model never saw:

| `full`, split baseline | train (199) | **held-out (51)** |
|---|---|---|
| materials typed `substance` (before → after) | 0% → 100% | **0% → 100%** |
| crystals typed `crystal structure` (before → after) | 98% → 79% | 98% → 76% |
| hasStructure among that side's crystals, via role (random) | 0.063 (0.030) | **0.139** (0.089) |
| same, untrained plain distance | 0.269 | 0.537 |
| hard-negative, via role (untrained plain) | 0.769 (0.813) | 0.715 (0.910) |

Typing generalizes cleanly to unseen materials. hasStructure does not: on held-out materials the
trained role (0.139) is barely above random (0.089) and far *below* the untrained model's plain
distance (0.537). That's the number the in-batch run has to beat.

**The other three runs were paused, then run.** They were first held back on request with a placeholder
that makes `train_ont.py` refuse to start (it won't overwrite a run folder holding different data) —
all three refused with 0 steps and the GPU went idle — then run later the same day with exactly the
commands below.

**One crash on the way, caused by a driver update — not the code.** The first `full` in-batch attempt
died at step 357/486 with `CUDA error: unknown error`, right after cuBLAS logged
`CUBLAS_STATUS_EXECUTION_FAILED` on an ordinary matmul, inside upstream's plain encode pass
(`hit_loss.py:46`), not the new in-batch code. No driver-reset event was logged; the laptop had resumed
from sleep three minutes before the run. Then the actual cause surfaced: the NVIDIA driver had
**auto-updated mid-session, 610.62 → 617.14** (CUDA 13.3 → 13.4) — replacing the kernel driver kills
every live CUDA context. Checked before retrying: `torch 2.14.0+cu130` still sees the GPU on the new
driver, and 200 large matmuls matched an fp64 reference to 0.001. The crashed attempt is kept as
`data/runs/full_split_inbatch_crashed_step357/`; the rerun reproduced its losses exactly (11.6920 at
step 1, 1.8305 at step 100, 1.5516 at step 200) and finished cleanly. Worth pausing automatic driver
updates during long runs. The session now also holds the machine awake while runs are going.

**Did the in-batch term actually fire?** Yes, counted rather than assumed: `rows_with_negative` 6,632 of
15,522 sampled exist rows (`full`) and 6,547 (`no_geometry`) — ~43% of all exist rows, i.e. ~85% of the
eligible ABox rows (the other half are TBox rows, excluded on purpose). Slightly fewer in `no_geometry`
because identical symmetry-only crystal texts are never paired. Step-1 loss went 8.04 → 11.69 with the
term on — the extra term contributing, not a worse start. Cost: none measurable (1.058 vs 1.064 s/step).

**Results, all four split runs** — held-out = the 51 materials in no training row; "among test
crystals" ranks each held-out material's crystal among only the 51 held-out crystals:

| held-out (51) | `full` base | `full` **in-batch** | `no_geometry` base | `no_geometry` **in-batch** |
|---|---|---|---|---|
| materials typed `substance` | 100% | 100% | 100% | 100% |
| crystals typed `crystal structure` | 76% | 76% | 76% | 76% |
| hasStructure via role, among test crystals (MRR) | 0.139 | **1.000** | 0.278 | **0.660** |
| — plain distance, no role | 0.274 | 1.000 | 0.409 | 0.651 |
| — hard-negative (random 0.679) | 0.715 | 1.000 | 0.896 | 1.000 |
| — among all 250 crystals | 0.045 | 1.000 | 0.106 | 0.302 |
| untrained, plain, among test crystals | 0.537 | 0.537 | 0.174 | 0.174 |
| *train side*, via role, among train crystals | 0.063 | 1.000 | 0.157 | 0.435 |
| median s/step · training time | 1.064 · 8.6 min | 1.058 · 8.9 min | 0.608 · 5.2 min | 0.617 · 5.1 min |

Random among 51 test crystals: MRR 0.089. Nothing collapsed in any run (0 confusable pairs within
1e-3; in-batch runs spread same-family materials further apart — within-family median ~3.6 → ~10.9).

**`full` in-batch scored a perfect 1.000 on unseen materials — too good to accept without checking.**
Step 16 deliberately left one shared channel in `full`: a material's sentence repeats its crystal's
exact `Lattice:` / `Volume:` / `Sites:` lines, and in-batch negatives are exactly the pressure that could
teach string-matching them. Tested on the held-out 51, perturbing sentences at evaluation time only:
- material's geometry lines **removed**: MRR 1.000 → **0.990** — so it isn't matching the material's
  lattice string;
- crystals' **lattice + volume** lines shuffled between crystals: **50/51** picks stay on the true
  crystal, **0/51** follow the moved numbers — the lattice numbers are ignored;
- crystals' **`Sites:` composition line** shuffled: only **12/51** stay — that's the signal.

So `full` learned to match a formula to its crystal's unit-cell composition (LiTi₂O₄ ↔ `Li:2, O:8,
Ti:4` — a ratio mapping, not a string copy), supported by the symmetry both sentences share, and does
it on materials it never saw. The honest caveat: every one of the 250 formulas in this KG is unique,
so composition alone identifies the crystal — `full`'s 1.000 shows the relation is now *learned*, but
it's an easy version of the task. A hard version needs polymorphs (same formula, different crystals),
which this KG doesn't contain. The baseline model, same probe: 2/51 follow the shuffled block — it
never learned this link at all.

**`no_geometry` is the informative one** — its crystals carry no composition, only family, space group
and crystal system (28 distinct texts among the 51 held-out crystals). The best any model can do there
is rank by symmetry perfectly and guess within same-symmetry groups: computed ceiling MRR **0.724**
held-out (0.506 train side). In-batch reaches **0.660 held-out — 91% of the achievable maximum** —
against the baseline's 0.278 (38%). That can't come from composition, because there isn't any: it's
the relation working as intended on symmetry alone.

**Conclusion.** Step 16's diagnosis was right: with contrast only against class labels, hasStructure
wasn't learned (held-out 0.139 / 0.278, *below* the untrained model in `full`). Giving the exist loss
crystal-vs-crystal negatives fixes it — on held-out materials, at no cost to typing (100% / 76%
unchanged in every run), no collapse, no speed cost. Recommended default for further runs:
`--in-batch-negs` on.

Commands used (from the repo root, ~9 / 5 / 5.5 min each on the RTX 4060):

```
.venv\Scripts\python train_ont.py --variant full --epochs 3 --batch-size 32 --data-prefix data/battgpt_merged_split --in-batch-negs --output data/runs/full_split_inbatch
.venv\Scripts\python train_ont.py --variant no_geometry --epochs 3 --batch-size 32 --data-prefix data/battgpt_merged_split --output data/runs/no_geometry_split_base
.venv\Scripts\python train_ont.py --variant no_geometry --epochs 3 --batch-size 32 --data-prefix data/battgpt_merged_split --in-batch-negs --output data/runs/no_geometry_split_inbatch
.venv\Scripts\python abox/phase5_checks.py --run data/runs/<run> --variant <variant> --split data/split.json
```

*(Pipeline status: leak fixed; held-out split in place; hasStructure learned and generalizing with
in-batch negatives. Still open: the spec's type-loss ablation; a real `val.json` — `best_lambda`
still comes from 2 TBox queries; refit the numeric scaler (Step 9) on `split.json`'s train materials
before export; and polymorphs, if hasStructure is ever to be tested harder than composition matching.
The 250-material KG was rebuilt on this machine in Step 18.)*


## Step 18 — Rebuilt the 250-material KG on this machine: identical material data (2026-09-23)

The KG K-Ont was built from (`battGPT/output/battgpt_kg_ont/battery_kg.ttl`) only ever existed on the
Mac — `battGPT` never committed it (Step 5), and the `output/battgpt_kg` folder on GitHub is the older
12-material KG (83,977 triples), not this one. Our own record says which file it was:
`entities.json`'s `meta.source_ttl` is `../output/battgpt_kg_ont/battery_kg.ttl`, 325,138 triples.

**Picked the right code version first.** `battGPT`'s latest commit (`f8a9958`, 23 Sep) postdates the KG
(extracted 22 Sep 09:31 UTC) and edits the ontology itself (`battgpt.ttl` +1,169/−540 lines), so it
would build a genuinely different KG. Checked out `50e635c` (22 Sep 09:18 UTC, "Add space-group/
stoichiometry heuristic ... candidate search") instead, cloned as a sibling folder. Python 3.12.10
(matching the Mac's `myenv312`) in `battGPT/.venv` with rdflib 7.6.0, pymatgen 2026.9.24, smact
4.0.0, mp-api 0.46.5. The MP key went in `battGPT/.env` (gitignored), checked with one live lookup
(`mp-5670` → LiTi2O4) without printing it.

**Same materials, checked before ingesting.** `populate_kg_ont.py --use-cache` reads the saved candidate
search (`K-Ont/data/candidate_materials.json`, copied to where the script expects it and hidden from
battGPT's git via `.git/info/exclude`). Calling the script's own `build_candidate_list` on it: the
**identical 250 material IDs** as the original KG — none added, none missing. The run: 250/250 ingested,
validation PASSED, exit 0.

**Compared, not assumed.** Validation report vs the original's: materials 250 = 250, crystals 250 =
250, sites 4,744 = 4,744, bonds 19,942 = 19,942, property nodes 2,118 = 2,118 — but triples **325,031 vs
325,138**. Re-extracted the rebuild with `abox/extract.py` and diffed it field by field against the
`entities.json` K-Ont trained on: **every material, crystal, unit cell, element, species, battery cell
and every property value is identical** (0 differences in any field). The only difference: three
space-group individuals present only in the original (`Fd3mIndividual`, `Ia3dIndividual`,
`PnmaIndividual`), referenced by no crystal. Traced them: they're defined in `f8a9958`'s ontology
(`hasCharacteristicSpaceGroup` for spinel/garnet/olivine) and absent from `50e635c`'s — so the original
was exported while that ontology edit was still uncommitted on the Mac, and the 107 missing triples are
ontology-level definitions carried in the export's ontology closure, not material data. (The original
`.ttl` isn't on this machine, so a triple-by-triple diff wasn't possible; the entity-level diff is the
evidence.) The newer pymatgen reproduced every site and all 19,942 bonds.

**Conclusion:** the rebuilt KG carries exactly the material data K-Ont was built and trained on; nothing
downstream needs regenerating. It lives in `battGPT/output/battgpt_kg_ont/` (uncommitted there, like the
original).

## Step 19 — Correction: what the no-geometry result actually shows (2026-09-23)

Step 17 called `no_geometry`'s held-out MRR (0.660 of a possible 0.724) "the relation working as intended
on symmetry alone" and said it "can't come from composition". The second half is true; the first
overclaims, and a probe shows why. The *material* sentence also states its own space group, crystal
system and structure family (they come from its crystal) — the same three fields that make up the
whole `no_geometry` crystal sentence. Removing those lines from the material sentences at test time
only (held-out 51, among 51 test crystals):

| material sentence at test time | in-batch model | standard model |
|---|---|---|
| as trained | 0.651 | 0.272 |
| without its space-group line | 0.333 | 0.131 |
| without its structure-family line | 0.524 | 0.268 |
| without all three symmetry lines | **0.093** (random 0.089) | 0.080 |

So the in-batch model learned to match the symmetry labels that a material and its crystal both state
— the only information that version shares between the two sentences — just as the `full` model
matches formula ↔ unit-cell composition (Step 17's probe). Both are genuine learned alignment, and
both generalize to unseen materials, but neither is the model inferring a structure from chemistry
alone. The deck's "strongest evidence" slide was reworded to say this.

## Step 20 — Compared with a teammate's parallel implementation, on the same data (2026-09-24)

A teammate built the same extension independently: [akshayks13/FYP_K-OnT](https://github.com/akshayks13/FYP_K-OnT).
Full comparison, measurements and a scale-up plan: [`COMPARISON_FYP_K-OnT.md`](COMPARISON_FYP_K-OnT.md).
In short:

- **Same data, verified.** His streaming extractor, pointed at our KG, returned the same 250 materials
  with zero field mismatches against our `entities.json`, so the pipelines could be compared directly.
- **His pipeline trained fine on this GPU** (220 s, 3 epochs, unmodified) and reported 100% held-out
  typing, hasStructure MRR 1.000 and 100% electrode-role accuracy.
- **Both relation numbers are leaks, measured:** the untrained encoder already scores hasStructure MRR
  0.895 (his crystal sentence is `"Crystal structure of <formula>"`); with the `Battery role:` line
  removed, his role accuracy falls to 0.895, exactly the majority-class share (17/19 cathodes).
  Typing is real in both.
- **His strengths:** a 5,000-material KG (8.37M triples), a streaming reader that handles it in about a
  minute, explicit hard-negative is-a rows for hasStructure, and fresh negatives per oversampled copy.
- **Next:** a same-data head-to-head of the two hasStructure training methods on leak-free sentences,
  then scale to 1,000 and 5,000 materials with polymorphs (estimates in the comparison doc).

Evidence kept: `data/fyp_compare/abox/phase5b_report.json`, `data/fyp_compare/leak_probe.py` + `.txt`.

## Step 21 — Head-to-head: our in-batch negatives vs the teammate's is-a rows, same data (2026-09-24)

**Setup.** Three ways of training hasStructure, on identical data: our KG, the Step 17 split (199/51),
and our leak-free sentences. Everything else unchanged (galen base, batch 32, 3 epochs, last epoch).
- **M1 ours:** relation rows (Concept = material sentence) + in-batch negatives (Step 17 runs, reused).
- **M2 his:** is-a rows `material ⊑ "has structure some <crystal>"` with explicit crystal wrong answers
  (one same-chemistry, then two others), relation rows with Concept = that text concept, no in-batch
  term. Ported into `abox/rows.py --hasstructure isa`, one change from his code: a wrong answer whose
  text equals the true crystal's is skipped (Step 16).
- **M3 both:** our relation rows + his is-a rows + in-batch negatives (`--hasstructure both`).

Checked before training: the default `--hasstructure relation` still reproduces the Step 17 rows
byte for byte; M2 and M3 add 474 (`full`) / 464 (`no_geometry`) is-a rows; no wrong answer equals its
right one; no held-out-only crystal text anywhere. One side effect: the merge rebalances the ontology
rows 1:1 against the larger material side (×17 instead of ×15), so M2 and M3 also see ~350 more
ontology rows than M1. M2 and M3 take ~20% longer (564 steps vs 486).

**Scoring** ([`abox/h2h_eval.py`](../abox/h2h_eval.py) → `data/runs/h2h_results.json`): each
held-out material ranks the 51 held-out crystals three ways, so no method is favoured by the rule it
trained for: via the rotation (ours), via the encoded text concept `"has structure some <crystal>"`
(his), and plain distance. Hard negatives are same-chemistry crystals drawn from all 250 (24
held-out materials have one). The scorer reproduces the Step 17 numbers exactly.

| held-out MRR (random 0.089) | `full`: rotation / text | `full`: hard-neg | `no_geometry`: rotation / text | `no_geometry`: hard-neg |
|---|---|---|---|---|
| untrained galen | — / 0.588 | 0.910 | — / 0.166 | 0.868 |
| standard OnT | 0.139 / 0.238 | 0.715 | 0.273 / 0.363 | 0.896 |
| **M1 ours** | **1.000 / 1.000** | 1.000 | **0.651 / 0.651** | 1.000 |
| **M2 his** | 0.863 / 0.948 | 1.000 | 0.637 / 0.651 | 1.000 |
| **M3 both** | 1.000 / 1.000 | 1.000 | 0.651 / 0.651 | 1.000 |

Typing is 100% for every trained model. `no_geometry`'s maximum is 0.724 (Step 17).

**What each relies on** (test sentences changed only; `data/runs/h2h_field_probe_full.txt`,
`abox/h2h_field_probe.py`):

| `full`, rotation / text | as is | crystal Sites shuffled | Lattice + Volume shuffled | material geometry removed |
|---|---|---|---|---|
| M1 ours | 1.000 / 1.000 | 0.317 / 0.306 | 1.000 / 1.000 | 0.990 / 0.971 |
| M2 his | 0.863 / 0.948 | 0.736 / 0.720 | 0.905 / 0.915 | 0.858 / 0.944 |
| M3 both | 1.000 / 1.000 | 0.352 / 0.371 | 1.000 / 1.000 | 0.980 / 0.990 |

For `no_geometry`, removing the three symmetry lines from the material sentence drops **every** method
to random (0.08–0.11), as in Step 19.

**Conclusions:**
- **`no_geometry`: no difference.** All three reach 0.651 of a possible 0.724, and all three match
  the symmetry labels both sentences state.
- **`full`: ours ≥ his.** M1 and M3 score 1.000; M2 scores 0.86–0.95. M2 isn't copying lattice
  strings (shuffling or removing them barely matters); it leans less on unit-cell composition (0.72
  when shuffled, vs 0.32 for M1) and spreads its matching over several shared fields, a bit less
  precisely.
- **Combining adds nothing:** M3 = M1, at ~20% more training time.
- **Keep M1** (no extra rows, top score). M2 is a valid alternative that needs no change to OnT's loss
  code, if a patch-free setup ever matters.
- **Limits:** one seed, 51 test materials. And none of the three shows more than matching information
  both sentences state, so the next step is still data with polymorphs (see
  [`COMPARISON_FYP_K-OnT.md`](COMPARISON_FYP_K-OnT.md) §5).

## Step 22 — Grew the KG: 1,000 materials with polymorph groups, on battGPT latest main (2026-10-01)

**Why:** Steps 17–21 all end the same way: hasStructure is only ever solved by matching information
both sentences state (formula, composition, symmetry labels). With one crystal per formula, that is
enough. The fix is data where it isn't: several crystals of the **same formula** (polymorphs).

**What changed (battGPT, branch `kont-grow-kg` from latest main `f8a9958`; not committed yet):**
- `pipeline/ingest/candidate_search.py`: `sweep_broad_pool()` (every Li/Na material on Materials
  Project with ≤0.15 eV/atom above hull, ≤40 sites, 2–5 elements) and `pick_polymorph_group()` (up to
  2 extra polymorphs per formula, within 0.05 eV/atom of the hull, most stable first).
- `scripts/populate_kg_ont.py --grow`: opt-in; the old 250-material path is unchanged without it.
  Fill order up to `--cap`: curated materials → every candidate the structure-family classifier
  labels → polymorph groups until 25% of the KG is in a group → the rest by energy above hull.
  Writes `selected_material_ids.json` (ids, groups, summary) next to the KG.
- Latest main changes the ontology (Garnet/Perovskite under OxideStructureFamily,
  `hasCharacteristicSpaceGroup`, BatteryCell `hasRole`), but **our TBox needs no change**: checked
  with rdflib against `f8a9958`'s `battgpt.ttl`, all 13 structure-family and 5 battery-role parents
  in `tbox/build_schema.py` match, no subclass is missing, and the 3 relations' domain/range match
  (belongsToElectrode's range is the documented simplification). `build_schema.py` already had
  Garnet/Perovskite under OxideStructureFamily.

**Measured:**

| | 250 KG (Step 18) | 1,000 KG (this step) |
|---|---|---|
| candidate formulas found | 248 | 9,386 |
| ingestion | 370 s | 1,386 s (1.39 s/material, 0 failures) |
| triples | 325k | 1,202,425 |
| validation | passed | passed, 0 errors, 0 warnings |
| structure family labelled | — | 436 (564 unlabelled) |
| battery role | — | 538 (462 none) |
| K-Ont extraction (`abox/extract.py`) | 9 s | 37 s, peak RAM 1.55 GB |

- **Polymorphs:** 102 formulas appear 2–3 times (251 materials). 96 of the 102 differ in space group,
  76 in crystal system and 29 in structure family. 16 groups have two members with identical
  (space group, system, family); only their geometry tells them apart.
- **Only 362 of 9,386 candidate formulas get a structure-family label.** Every one is included, but at
  5,000 materials ~90% will have no family. Family typing stops growing with the KG; material
  typing, hasStructure and the numeric vector do.
- The 5,000 selection (dry run): 527 polymorph groups, 1,250 materials. The 1,000 selection is nested
  inside it.

**K-Ont side, done:**
- **UTF-8 bug on Windows:** `extract.py`, `verbalize.py`, `rows.py`, `numeric.py`, `split.py` and
  `merge_datasets.py` used the platform default encoding, so on this machine they wrote cp1252
  (`g/cm³`, `μB`) and would crash on anything outside it. The 250-material files were UTF-8 only
  because they were built on the Mac. Now explicit `encoding="utf-8"` everywhere; re-extracting the
  1,000 KG gives a file identical to a converted copy except the timestamp.
- **`abox/split.py --group-polymorphs`:** a formula is one unit, so each polymorph group sits wholly
  on one side; stratified by family ("mixed" when polymorphs differ). Off by default, and the
  250-material `data/split.json` regenerates identically. On the 1,000 KG
  (`data/split_grow_1000.json`): 803 train / 197 test, 16 of 102 polymorph groups in test, 0 formulas
  split across sides.

- **Training data for the 1,000 KG** (`data/battgpt_merged_grow_1000_split_{full,no_geometry}/`):
  803 training materials → 9,248 ABox is-a rows + 1,574 ABox relation rows (803 hasStructure, 351
  hasStructureFamily, 420 belongsToElectrode) per variant; vocabulary check passed. Only 10 of 1,000
  materials have real electrode data (battery cells). **The oversampling problem arrived early:**
  balancing 1:1 now repeats the 174 TBox is-a rows 53× and the 3 TBox relation rows **525×**
  (merge_datasets.py warns). At 5,000 that would be ~260× / ~2,600×.

**First training on the 1,000 KG** (TBox kept 1:1 as in the 250 runs, so results compare; in-batch
negatives; 3 epochs, batch 32; `data/runs/{full,no_geometry}_grow1000_inbatch/`):

| | `full` | `no_geometry` |
|---|---|---|
| steps / wall time | 1,734 / 38 min | 1,734 / 19 min |
| median step (KG build sharing the CPU) | 1.27 s | 0.63 s |
| peak GPU memory | 1.25 GB | 0.93 GB |

Held-out (197 materials, in no training row), untrained → trained; `abox/phase5_checks.py`:

| | `full` | `no_geometry` | random |
|---|---|---|---|
| material typed "substance" | 0% → **100%** | 0% → **100%** | — |
| crystal typed "crystal structure" | 98% → 71% | 93% → 77% | — |
| hasStructure among the 197 test crystals (MRR) | 0.33 → **0.985** | 0.08 → 0.45 | 0.03 |
| hasStructure, same chemical system | 0.71 → 0.94 | 0.63 → 0.87 | 0.55 |
| **polymorphs (42 materials), as is** | 0.79 → **0.976** | 0.71 → **0.984** | 0.651 |
| **polymorphs, structure lines removed** | 0.66 → **0.651** | 0.63 → **0.647** | **0.651** |

- **New check F** (`phase5_checks.py`): rank each material's crystal among only its same-formula
  polymorphs. The material sentence restates its crystal's space group, crystal system, lattice,
  volume and site counts verbatim (e.g. LiVO2 `Fd-3m (#227)` vs `P2/c (#13)`), so "as is" can be
  solved by string matching; "structure lines removed" drops those lines from the material sentence
  at test time, leaving properties (band gap, formation energy, magnetization, stability, role).
- **Result: polymorph identification is exactly random once the shared lines are gone**, in both
  variants and on training materials too (`full` 0.671 vs 0.676 random). The model matches what both
  sentences state; it has not learned property → structure. This is the cleanest form yet of
  Steps 17/19/21's conclusion, and the 250 KG could not show it (no polymorphs).
- Material typing generalises (100% held-out); no collapse (class median distance 13.5 → 20.8,
  material nearest-neighbour min 0.37).
- **Crystal typing regresses** (`full` 99% → 65% over all crystals; 181 now nearest "polyanion
  structure family"): crystals drift toward their family class. Same direction as the 250 run (78%),
  stronger here.
- **Implication:** more materials alone won't produce structure learning. Before training at 5,000,
  either the material sentence must stop restating its crystal, or training needs a signal that
  forces property → structure.

**First 5,000 build: invalid, rebuilding.** It ran 13:18–15:46 (ingestion 2 h 4 min, 5,546,356
triples) but **validation failed**: 52 unit cells without lattice parameters. Cause: a ~7 min DNS
outage (15:00–15:07, `getaddrinfo failed` for api.materialsproject.org). For every material fetched
in that window `MPIngester` silently returned a placeholder record (formula = the material id, no
composition, no structure) and the script kept it. Fix in `populate_kg_ont.py`: a placeholder is
retried with backoff (30/60/120/240 s), and if any material still fails the script exits before
building the graph instead of writing fake materials. The 1,000 KG had 0 placeholders. Bad output
kept as `output/battgpt_kg_grow_5000_INVALID_dns_outage/`; rebuild started 15:49.

**Next:** build 5,000 (extraction should need ~8 GB if linear in triples); rows with a held-out split that keeps each polymorph group on one side; the scale
fixes from [`COMPARISON_FYP_K-OnT.md`](COMPARISON_FYP_K-OnT.md) §5 Step 3; retrain at 1,000.

**5,000 rebuild (same day):** passed, 0 errors, 0 warnings, 5,602,266 triples, no placeholders, no
retries needed. `abox/extract.py` on it: 210 s, peak RAM 7.31 GB (`data/battgpt_abox_grow_5000/`).
527 polymorph groups (1,250 materials; 489 differ in space group, 37 in structure family); all
1,000 materials of the 1,000 KG are inside it.

## Step 23 — Material sentences that don't restate their crystal: still no structure learning (2026-10-01)

**Why:** Step 22's check F showed polymorph identification is pure matching of the lines the
material sentence copies from its crystal. Test: train without them.

`abox/strip_material_structure.py` drops every structure line (space group, crystal system,
structure family, `Structure:`, lattice, volume, density, sites) from the material sentences of the
1,000 KG (`data/battgpt_abox_grow_1000_nostruct/`); crystal sentences unchanged; same split, rows,
settings (`data/runs/{full,no_geometry}_grow1000_nostruct/`, 20.5 / ~15 min).

| held-out (197) | `full` crystals | `no_geometry` crystals | random |
|---|---|---|---|
| material typing | 100% | 99.5% | — |
| hasStructure among the 197 test crystals | 0.881 | 0.091 | 0.03 |
| same chemical system | 0.60 | 0.54 | ~0.55 |
| **polymorphs (42)** | **0.651** | **0.613** | **0.651** |

- With `full` crystals the model still finds the crystal among all candidates (0.88), but only by
  composition (formula vs the crystal's `Sites:` counts); among same-chemistry crystals it is at
  chance. Polymorph scores equal random EXACTLY on test and train: since every member of a group is
  scored, that means every sibling gets the same ranking -- the material's properties (band gap,
  formation energy, magnetisation, stability) don't move it at all.
- **Conclusion:** with this setup OnT does not learn property → structure.

## Step 24 — battGPT pipeline: the 8 ontology terms MP could fill but the pipeline didn't (2026-10-01/06)

Ontology coverage, measured on the 1,000 KG against `battgpt.ttl`'s own 91 terms: 71 used.
8 more were available from Materials Project but never written. Fixed on battGPT branch
`kont-grow-kg` (not committed there yet):
- 5 property classes (`BandGapProperty` … `ShearModulusProperty`): nodes were typed only as
  `emmo:Property`; now also as their own class (`triple_generator.py`).
- `hasOxidationState`: live MP structures carry none; pymatgen's `BVAnalyzer` (bond valence, MP's
  own method) now assigns them; metals/intermetallics stay without (`pymatgen_processor.py`).
- `hasSmactValidity`: never written, and the old logic defaulted to "valid" whenever oxidation
  states were missing (= every live material). Now SMACT's own `smact_validity()`; unknown → nothing.
- `belongsToCrystalSystem`: space group → crystal system link was never asserted.
- Thin before: voltage/capacity came from a 10-entry cache; now MP's insertion-electrode endpoint is
  queried live (cache first), with an explicit rule when a material sits in several electrodes.

Rebuilt 1,000 KG (`output/battgpt_kg_grow_1000_v2`): valid, 1,212,386 triples; property classes
1,000 each (elastic 76); oxidation states on 18,370 / 20,374 sites (90%); SMACT valid 732, not 268;
voltage/capacity 296 materials (was 10). Now 79 / 91 terms used; the rest: 6 cell-operation terms
(need lab data, not in MP), 5 abstract parents, 1 schema axiom (`hasCharacteristicSpaceGroup`).
The 5,000 KG has not been rebuilt with these fixes.

## Step 25 — Towards novel cathode CIFs: Phase A (structure from composition) and Phase C (CrystaLLM) (2026-10-06)

**Goal reframed:** generate CIFs for NEW cathode compositions. A new composition has only its
formula, elements, guessable oxidation states and intended role -- no structure and none of MP's
structure-derived properties.

**Phase A** (`abox/phaseA_features.py` with battGPT's venv for pymatgen, `abox/phaseA_eval.py`):
predict the ground-state space group of 719 held-out formulas of the 5,000 KG (none in any OnT
training row) from composition only.

| method | SG top 1 | top 5 | cathodes (174), top 5 |
|---|---|---|---|
| most common | 0.17 | 0.38 | 0.37 |
| same stoichiometry pattern | 0.37 | 0.66 | 0.64 |
| nearest compositions | 0.27 | 0.55 | 0.53 |
| **random forest, composition features** | **0.50** | **0.73** | **0.78** |
| best OnT embedding (no_geometry, linear) | 0.36 | 0.59 | 0.60 |
| random forest + OnT embedding | 0.37–0.43 | 0.65–0.69 | 0.65–0.72 |

OnT embeddings of composition-only sentences add nothing (they make the random forest worse).
On CrystaLLM's own held-out test set (external; `abox/phaseC_predict_sg.py`) the same random
forest is much weaker: top-5 0.47 on 55 cathode-like, 0.26 on all 971 Li/Na compositions.

**Phase C** (`abox/phaseC_generate.py`, CrystaLLM small, `.venv-crystallm`): 100 held-out
compositions (55 cathode-like), 10 CIFs per prompt, StructureMatcher vs the known structure.

| prompt | valid | matches | found / 100 | cathodes found / 55 |
|---|---|---|---|---|
| composition | 95% | 2.7% | 5 | 1 |
| + RF top-1 space group | 83% | 0.8% | 1 | 1 |
| + RF top-5 | 82% | 0.2% | 1 | 1 |
| + true space group | 99% | 5.7% | 6 | 1 |

A correct space group helps (Na2LaOs 3→10 of 10; Li2ZnCr 0→10); our predicted ones hurt (wrong for
the findable materials, biased to 225). The small model finds 1 of 55 cathodes under any prompt.
Fixed on the way: current pymatgen writes monoclinic groups in full form (`P12_1/c1`) that
CrystaLLM's vocabulary lacks -- they were silently dropped until mapped to short form.

**Next:** the large CrystaLLM (2.2 GB, ~10 s/sample on the 4060, ~4.5 h for 55 × 3 prompts × 10)
moves to a workstation: [`WORKSTATION_SETUP.md`](WORKSTATION_SETUP.md).

**Same day, later: K-Ont only, reproducible.** Phase C no longer imports CrystaLLM from the
teammate's repo: the authors' `crystallm` package is sparse-cloned into `K-Ont/CrystaLLM`
(github.com/lantunes/CrystaLLM, commit 8e81a86, gitignored) and used unmodified. It calls
`SymmOp.as_xyz_string()`, renamed `as_xyz_str()` in current pymatgen -- unpatched, every generated
CIF fails post-processing (0 valid); `phaseC_generate.py` now adds the alias itself. Sampling was
unseeded (LiFeSO4F's oracle prompt: 8/10 one run, 2/10 the next); it is now seeded per material and
prompt (`--seed`, default 1337) and two identical runs gave identical results. The small-model table
above came from the unseeded run, so its per-material counts are one sample of that noise.

## Step 26 — Phase C scoring bug: the reference structures were incomplete (2026-10-07)

**Every Phase C match count so far is invalid.** CrystaLLM's test-set CIFs store only the asymmetric
unit with a placeholder `'x, y, z'` operator; they must go through the same `postprocess()` as
generated CIFs. Our script read them directly, so references were missing most atoms (Li2ZnSiO4: 8
sites instead of 32, volume per atom 4x too large) and the matcher compared full generated crystals
with fragments. Only space-group-1 references survive intact -- which is why LiFeSO4F (P1) was the
only material ever matched. A second trap on the way: the test CIFs are indented by pymatgen, and
CrystaLLM's `replace_symmetry_operators()` only recognises the compact layout the model writes, so
whitespace is collapsed first. `phaseC_generate.load_truth()` now does both; all 100 laptop
references rebuild to their full cell composition. Generated CIFs were always fine and are kept, so
re-scoring needs no regeneration (`abox/phaseC_nearmiss.py`, which also reports right composition,
right space group, loose match and volume ratio). New: a sanity set of 20 well-known materials
CrystaLLM trained on (`abox/phaseC_make_sanity.py`; LiCoO2 3/3 in a smoke test), CHGNet stability
scoring against the known structure (`abox/phaseC_chgnet.py`, ~15 s per relaxation on 4 CPU threads)
and an overnight queue for the workstation (`abox/phaseC_overnight.py`).

## Step 27 — Phase C, corrected: CrystaLLM recovers most unseen cathode structures (2026-10-08)

Workstation overnight queue (`abox/phaseC_overnight.py`, finished 03:26, all jobs exit 0), with the
Step 26 reference fix. Strict match = CrystaLLM benchmark tolerances; "found" = at least one of 10
samples matches.

| 55 unseen cathode-like | large: found | large: CIFs matching | small: found | small: CIFs matching |
|---|---|---|---|---|
| composition only | **44/55** | 64% | 37/55 | 47% |
| + RF top-5 space groups | 28/55 | 11% | 20/55 | 8% |
| + true space group | **50/55** | 81% | 43/55 | 58% |

Calibration on 95 non-cathode Li/Na test compositions: large 87/95 (composition) and 93/95 (true
space group), small 81/95 and 93/95 -- the pipeline works. CHGNet (5 candidates per prompt, relaxed):
89-94% of the large model's candidates end within 0.05 eV/atom of the known structure; picking the
lowest-energy candidate gives the right structure for 39/52 materials (composition) and 47/54 (true
space group); for 6-8 materials CHGNet finds a candidate below the known structure.

- **Steps 25's Phase C table and "1 of 55" were artefacts of the Step 26 bug.**
- A correct space group helps (cathodes 64% -> 81% of CIFs; others 46% -> 93%); our random forest's
  guesses hurt, because CrystaLLM's own space-group choice (70% right on cathodes) beats them (RF top-1
  ~24%). A KG signal helps only if it identifies the structure better than CrystaLLM already does.
- The sanity set (training-set materials) scored low (4-13/20) because several references were
  primitive or non-standard MP cells: 6/7 matched where the cell was the conventional standard cell.
  It is a flawed check, superseded by the calibration set.
- Next: a novel-cathode pilot (substitution -> CrystaLLM large -> CHGNet), Step 28.

## Step 28 — Novel-cathode pilot, set up (2026-10-08)

`abox/novel_propose.py` (laptop, needs the MP key): 658 cathode parents from the 5,000 KG (<= 0.05
eV/atom, conventional cell <= 40 atoms, a redox transition metal, no precious/toxic elements) ->
1,276 SMACT-valid substitution children (TM swap at the same oxidation state, or Li <-> Na) -> 311
already in Materials Project -> 965 novel; the 200 with the smallest ionic-radius mismatch (<= 2 per
parent, 145 parents) in `data/crystallm/novel_candidates.json` (108 Na, 92 Li; median 28 atoms;
median theoretical capacity 115 mAh/g, an upper bound). Each keeps its parent's conventional cell and
space group. Workstation queue `abox/novel_queue.py`: large CrystaLLM, 10 samples each for
composition-only and parent-space-group prompts (the latter a KG analogue), CHGNet relaxation of up to
5 per prompt (`abox/novel_chgnet.py`), lowest-energy structure kept per composition.

## Step 29 — KG-steered generation: chemistry priors from the KG, plausibility scoring (2026-10-08)

Goal restated: use the KG/ontology to steer CrystaLLM's output quality. Text hints about the structure
don't beat CrystaLLM's own judgement (Step 27; a KG parent's space group is right for only 10/22 test
cathodes with a plausible parent, and never where CrystaLLM failed), so the KG supplies what CrystaLLM
lacks: chemistry statistics. `abox/kg_priors.py` -> `data/crystallm/kg_priors.json` from the 5,000 KG:
bond-length distributions for 875 element pairs (433,674 CrystalNN bonds; Li-O median 2.10 A, Co-O
1.95 A), coordination-number frequencies per element (Mn: 6-fold at 706 of 897 sites), per-element
volumes (cell volume predicted to 6.7% median error). `abox/kg_steer.py` scores a generated
structure (bond z, coordination likelihood, volume fit, clashes; weights fixed a priori) and evaluates
on the Phase C runs whether the KG's top pick is the right structure more often than a random pick,
and how it compares with CHGNet's lowest-energy pick. ~5 s per structure (CrystalNN); runs on the
workstation.

## Step 30 — KG-steering results; steered sampling and ontology requirements (2026-10-08)

Workstation evaluation (`data/crystallm/kg_steer_eval.json`), Phase C generations, truth known:

| | random pick | KG top-1 | match rate, all / KG-plausible | KG-plausible share |
|---|---|---|---|---|
| large, composition (55 cathode-like) | 62.9% | **71.2%** | 63.7% / 69.7% | 75% |
| small, composition | 45.5% | **55.8%** | 47.8% / 63.3% | 57% |
| large, true SG | 81.6% | 83.3% | 81.6% / 89.4% | 74% |
| small, true SG | 58.8% | 61.1% | 59.7% / **79.8%** | 56% |
| large, composition (95 non-cathode) | 46.0% | 41.1% | 46.0% / 63.4% | 18% |

- In the cathode domain the KG's chemistry priors select the right structure 8-10 points more often
  and raise filter precision by 6-20 points. On the non-cathode (mostly intermetallic) set, the
  ionic-compound priors mislead the top-1 pick: the steering is domain knowledge, valid where the KG
  represents the domain.
- CHGNet's lowest-energy pick is still better on the same 5-candidate pools (75% vs 67%, large).
  Correction: the KG score is NOT much cheaper (CrystalNN ~5 s/structure vs CHGNet ~8 s).
- Next (`abox/steer_queue.py`): combined KG-filter -> CHGNet selection; KG-steered sampling
  (`abox/kg_steer_sample.py`: generate until 5 KG-plausible, max 40, vs the first 5 unsteered); the
  pilot's novel structures checked for KG plausibility and for keeping the parent's framework
  (`abox/novel_steer_analysis.py`, StructureMatcher.fit_anonymous vs the parent; 31 of 200 parents
  carry an ontology structure family), giving a KG-steered shortlist.

## Step 31 — Combined selection (laptop s1) and a validated stability screen (2026-10-08)

**Combined KG filter -> CHGNet** (`kg_steer.py --save-scores`, cathode-like, composition prompt; the
non-cathode re-scoring crashed on laptop memory and is not needed): large 75.0% (= CHGNet alone 75.0%)
with 10% fewer relaxations; small 59.6% vs CHGNet 57.7% with 22% fewer; true-SG prompt mixed (large 83.3
vs 87.0, small 72.2 vs 68.5). The KG's clearest value stays selection without a physics model (+8-10
points over random). Per-CIF scores: `data/crystallm/kg_scores_{large,small_seeded}.json`.

**Stability screen** (`abox/stability_hull.py`): CHGNet-relaxed energy on the Materials Project phase
diagram (MP's corrected entries for the chemical system). First run was wrong: it applied MP2020
corrections to CHGNet energies, which already include them (raw CHGNet vs MP corrected: median +0.026
eV/atom on 12 known cathodes) -- 58/60 landed on the hull. Fixed (raw CHGNet energy). On 60 known
cathodes from the KG: all 10 MP-unstable (> 0.03 eV/atom) flagged > 0.03; 21/24 MP-stable within 0.05;
93% within 0.05 of MP; MAE 0.022; bias +0.017 (reads slightly less stable); rank correlation 0.39 over
a narrow 0-0.15 range. Rule for novel candidates: predicted e_above_hull <= 0.05 eV/atom = plausible;
it separates stable from unstable but cannot finely rank near-stable ones.

## Step 32 — KG-steered sampling does not help; KG selection: small, real but uncertain gain (2026-10-08)

`abox/kg_steer_sample.py` on the laptop (large CrystaLLM, batches of 5 -- batches of 10 ran out of the
4060's 8 GB on 32-atom cells; 55 cathode-like test compositions, 103 min): generate until 5 candidates
are KG-plausible (max 40). On the 47 compositions where both sets exist, first-5 unsteered 67.7% vs
first-5 KG-plausible 67.9% correct (7 differ: 4 better, 3 worse) at 13.6 samples per composition instead
of 5. 3 compositions never produced the right composition (Na4Al3Fe(SiO3)8, Li4Mn2Fe3Te3O16,
K4Na4Mo5(WO8)3). Resampling until plausible is dropped as a mechanism: ~75% of candidates pass anyway.

KG top-1 minus random pick, bootstrap 95% CI over compositions:

| sample set | gain | 95% CI |
|---|---|---|
| Phase C large (composition) | +8.2 points | [+0.9, +16.6] |
| Phase C small (composition) | +10.3 | [+1.5, +19.4] |
| steered-sampling run, large | +1.7 | [-6.1, +9.5] |

The KG's value is in selecting among CrystaLLM's samples, and it is modest: positive in all three
independent sample sets, clearly above zero in two, uncertain in size at ~52 compositions per run.

## Step 33 — Task A-test: seeding CrystaLLM with a KG analogue steers its output (2026-10-08)

`abox/seeded_generate.py --set test` (laptop, large model, 82 min): the 22 test cathodes with a
chemically plausible one-swap KG analogue (`test_analogues.json`); target = the analogue's conventional
cell with the swap, volume scaled by the KG volume model; 10 samples per level, same seeds.

| | composition | + analogue SG | + analogue lattice | substitution (control) |
|---|---|---|---|---|
| valid | 94.1% | 99.5% | 100% | 100% |
| right composition | 93.2% | 99.1% | 100% | 100% |
| keeps the analogue's framework | 42.9% | **68.3%** | 67.3% | 100% (by construction) |
| matches the true structure (per CIF) | 34.6% | **44.5%** | 41.8% | 40.9% |
| compositions found | 11/22 | 11/22 | 10/22 | 9/22 |
| KG-plausible | 72% | 72% | 73% | 95% |

Paired per composition, + analogue SG vs composition, bootstrap 95% CI: **framework compliance +26.9
points [+13.7, +40.8] (12 compositions better, 1 worse)**; validity +5.5 [0.0, +14.1] (3 better, 0
worse); true-structure share +11.0 [+0.3, +24.7] (6 better, 2 worse). The lattice seed adds nothing
over the space group. When the analogue's SG is the true one (10/22) the SG seed finds 10/10
(composition 9/10); when it isn't (12/22), 1/12 (composition 2/12) -- seeding follows the KG
analogue, right or wrong. Best-energy structures are within a few meV/atom of plain substitution.

First direct evidence for the claim: conditioning on a KG-retrieved analogue makes CrystaLLM comply with
the ontology requirement (keep the framework) far more often and stay valid, at no loss in finding the
true structure. Limits: 22 compositions; whether the requirement is *right* depends on the analogue.

## Step 34 — Task B2: KG-reward preference pairs for DPO (2026-10-09)

`abox/dpo_pairs.py` (laptop, small model, 8 samples per composition; reward fixed beforehand: invalid
or wrong composition -100, else -kg_total - 10 max(0, dE vs the KG structure)).

| | train | val |
|---|---|---|
| compositions / samples | 595 / 4,760 | 150 / 1,200 |
| valid / right composition | 96.7% / 93.7% | 97.3% / 95.1% |
| KG-plausible (of right composition) | 58.2% | 59.3% |
| matches the KG structure | 46.5% | 44.4% |
| median dE | +0.0019 eV/atom | +0.0014 |
| **pairs** (skipped: rewards within 0.5) | **512** (83) | **122** (28) |
| rejected because: KG-implausible / wrong comp / invalid / worse dE-KG | 297 / 73 / 61 / 81 | 75 / 16 / 9 / 22 |
| chosen: KG-plausible / matches truth | 76.4% / 53.1% | 73.0% / 51.6% |

The pairs mostly teach "avoid KG-implausible structures" (58% of pairs), then validity and composition.
The chosen samples match the true structure more often than samples in general (53% vs 47%), so the KG
reward is aligned with correctness, not only with itself. Because 41% of true-structure samples fail
the KG plausibility check (strict priors), B3 must use the strict match as a held-out check against
reward hacking.

**Fix during the run.** 5 of 600 train compositions crashed scoring: their corpus CIF does not rebuild
to its own cell (symmetry expansion duplicates sites, e.g. mp-1296443 Li4Fe3CoO8 -> Li12Fe9Co3O32).
Scoring now drops such compositions; `kg_corpus.py` now rejects them. The rebuilt corpus: 3,688 / 476 /
456 (75 dropped as "does not rebuild", 200 as too long). B3 trains only on the rebuilt corpus and
drops any pair whose id is no longer in it.

**B3 protocol (not run).** Start from CrystaLLM small; optional SFT on the rebuilt KG corpus train split;
then DPO (beta 0.1, lr 1e-6, 1-2 epochs over 512 pairs; val pairs for early stopping on the DPO loss).
Evaluate on 100 held-out KG test compositions, 8 samples each, base vs SFT vs SFT+DPO, same seeds:
valid, right composition, KG-plausible, strict match to the KG structure, CHGNet dE; paired bootstrap
over compositions. Success = KG-plausible up with strict match and validity not down.

## Step 35 — Task D paused; B3 scripts; KG corpus put in CrystaLLM's layout (2026-10-09)

Task D (MatterGen) is paused by decision; its notes stay in `docs/TASK_D_NOTES.md` and `~/taskD`.

**Corpus layout bug (found while smoke-testing B3).** B1 wrote pymatgen's CIF layout: a `# generated
using pymatgen` header (tokenizes to `<unk>`), indented loop keys and `1.0` occupancies, none of which
CrystaLLM ever saw or writes. Base CrystaLLM-small loss on these CIFs: **4.7**; after
`kg_corpus.layout()` (no comments, no indentation, single spaces, occupancy `1`): **0.24**. Fine-tuning
on the old layout would mostly have taught the layout. Rebuilt corpus: 3,738 / 481 / 463. B2 is not
affected (prompts are the `data_` line only; references are parsed through the same normaliser).

**Contamination.** Base loss 0.24 means the KG CIFs (from MP) are largely in CrystaLLM's training data.
So B3's primary evaluation is CrystaLLM's own held-out test set (100 Li/Na compositions,
`--targets crystallm`); the KG test split (`--targets kg`) is secondary.

**`abox/kg_dpo.py`** (stages sft, dpo, eval, report; smoke-tested end to end on the laptop):
SFT lr 3e-5, up to 3 epochs, early stop on val loss; DPO beta 0.1, lr 1e-6, 2 epochs, batch 4 pairs,
policy and reference without dropout (CrystaLLM's attention applies dropout even in eval mode -- with
it the start loss was 0.77, without it exactly ln 2); eval 8 samples x 100 compositions per model, same
seeds; report = paired bootstrap vs base and vs SFT. Acceptance (fixed now): KG-plausible share up
(CI low > 0) with strict-match share and validity not down (CI low > -5 points).
**`abox/run_workstation_b3.py`**: corpus rebuild -> (pilot s3 in parallel) -> SFT -> DPO -> eval both
target sets -> reports.

## Step 36 — K-Ont v2 on the 5,000 KG: every pass criterion met (2026-10-15)

**Why.** The 1,000 run (Step 22, re-checked with new checks G/H/I) learned the ontology (TBox axioms MRR
0.28 -> 0.97) and material typing (100%), but its family and role "predictions" were copied from the
`Structure family:` / `Battery role:` lines inside the sentence being classified: with the line hidden,
role 85% vs 84% always-cathode (1 of 15 anodes), family 44% vs 47% always-NASICON. Crystal typing fell to
71% held-out (35% of all crystals nearest a family class).

**Changes (all opt-in flags; old runs regenerate unchanged).**
- `verbalize.py --no-labels`: no family/role lines in material or crystal sentences.
- `rows.py --crystal-family-negatives`: the 4 family-tier classes as wrong answers for "crystal structure".
- `rows.py --label-individual-repeat 20`: the 13 canonical family/role individuals typed under their class
  (as battgpt.ttl asserts, e.g. PositiveElectrodeRoleIndividual a PositiveElectrodeRole).
- `merge_datasets.py --tbox-type-share 0.15 --tbox-exist-share 0.05`: TBox repeated 63x / 101x instead of
  1:1 (~360x at this size).
- `phase5_checks.py`: G belongsToElectrode, H hasStructureFamily (as is / label lines removed, majority
  and balanced baselines), I hierarchy (TBox axioms + label individuals); chunked distances for 5,000.
- Data: 5,000 KG, `split_grow_5000.json` (--group-polymorphs): 3,982 train / 1,018 held-out, 109 of 527
  polymorph groups held out. 62,355 ABox type rows + 10,962 TBox; 5,740 + 303 exist rows.

**Run** `data/runs/full_grow5000_v2` (full, galen, in-batch negatives, batch 32, 3 epochs): 6,876 steps,
2 h 20 min, 1.15 s/step, peak GPU 1.23 GB (RTX 4060 laptop).

| held-out (1,018 materials) | untrained | 1,000 run | **5,000 v2** | criterion |
|---|---|---|---|---|
| material typing | 0% | 100% | **100%** | >= 95% ✓ |
| crystal typing | 100% | 71% | **99.7%** (all 5,000: 4,984 right, 16 at "layered oxide structure") | >= 95% ✓ |
| ontology axioms, parent first (MRR) | 0.28 | 0.97 | **0.97** (15/16 at rank 1) | >= 0.9 ✓ |
| family/role individuals typed | 0.96 | 0.92 | **1.00** | |
| **role, no label line** (n=396) | 67% | 85% (maj 84%) | **100%** (maj 84%; anodes 64/64) | > majority ✓ |
| **family, no label line** (n=86) | 30% | 44% (maj 47%) | **98.8%** (maj 47%; balanced 0.997 vs 0.11) | > majority ✓ |
| hasStructure among held-out crystals | 0.17 | 0.985 | **0.982** (random 0.007; same-chemistry 0.966) | |
| polymorphs, structure lines removed | 0.66 | 0.65 | 0.67 (random 0.67) | not a criterion |
| crowding: nearest-neighbour min / median pairwise | 1.22 / 9.1 | | 0.58 / 19.2 | no collapse ✓ |

Binomial 95% lower bounds: role 396/396 -> 99.1%; family 85/86 -> 93.7%; both far above majority.

**What this does and does not mean.** No label text reaches the model (0 sentences contain either line;
the label strings appear only as the 13 individuals' own type rows). The family and role it predicts for
unseen materials therefore come from the formula, properties and space group in the sentence. But the KG's
labels are themselves rules over exactly those inputs (battinfo_mapper: alkali + transition metal +
O/P/S/F -> cathode, Ti+O or Si -> anode; structure_family_mapper: curated list, else atom ratio AND space
group), so ~100% means K-Ont reproduces the KG's labelling rules from chemistry -- it learned the
ontology-grounded concepts of this KG, not lab-verified electrochemistry. Polymorphs remain
indistinguishable from properties alone, as expected (Step 22/23).

## Step 37 — K-Ont vectors exported and connected to CrystaLLM: no real gain yet (2026-10-15)

**Export** (`abox/export_embeddings.py` -> `data/kont_export/grow5000_v2/`, npz not in git): the 5,000 v2
model encodes 5,000 materials, 5,000 crystals, 85 elements and 23 classes (384-d, Poincaré ball + logmap0
tangent copy). The generation vector `material_cond` is the material sentence WITHOUT its structure lines
(formula, chemistry, flags, properties only), so it cannot hand the generator its answer.

**Conditioning** (`abox/kg_condition.py`): CrystaLLM small + a 4-token soft prefix proj(K-Ont vector),
fine-tuned with the projection on the KG corpus (3,733 train / 481 val CIFs, 3 epochs, lr 3e-5 / 1e-3).
Control: identical fine-tune with a constant prefix (no K-Ont information). Best val loss: **K-Ont 0.253
vs constant 0.269** -- the vector does help the model fit CIFs. Generation uses a key-value-cached
sampler for all arms (checked: max logit difference 2e-5 vs the full forward, same top token 100%; ~9x
faster). Test: the 85 KG-test materials also held out from K-Ont, composition prompt, 16 samples each.

| (85 unseen, 16 each) | base | fine-tune, no K-Ont | **fine-tune + K-Ont** | K-Ont, shuffled vectors |
|---|---|---|---|---|
| valid | 98.8% | 99.3% | 99.4% | 99.2% |
| right composition | 96.1% | 93.9% | 92.8% | 92.6% |
| **matches the true structure** | 39.3% | 41.9% | **42.5%** | 41.2% |
| materials with >= 1 match | 63.5% | 61.2% | 61.2% | 61.2% |
| KG-plausible | 47.9% | 48.5% | 49.3% | 48.9% |

Paired bootstrap, true-structure share: K-Ont vs no-K-Ont **+0.6 [-0.8, +2.0]** (fails the pre-set rule:
CI low > 0); K-Ont vs shuffled **+1.3 [+0.2, +2.6]** (the vector's content matters, slightly); K-Ont vs
base +3.2 [-0.7, +7.3]. Composition share falls with any fine-tuning (-3.3 vs base).

**Reading.** Plugging the vector in works mechanically and the model uses it (lower val loss, beats
shuffled), but it adds almost nothing to *reproducing a known structure from its formula*: here the
formula already carries most of what the vector holds (the KG's family/role labels are rules over the
formula), and the test asks for one specific known structure. The place a KG vector can add information
the prompt does not have is *steering* -- asking for a requirement (family, role) and measuring
compliance, which is what worked in Task A (+27 points framework compliance from a KG analogue). Next:
condition on the target concept (e.g. the olivine / cathode concept vectors) and measure whether the
generated structures follow it.

## Step 38 — Strong K-Ont injection (analogue crystal vector, deep adapters, guidance): v1 failed, v2 fixed, still no significant gain (2026-10-15)

`abox/kg_condition2.py`. Condition = K-Ont embedding of a KG analogue's crystal (train: same-prototype
neighbour; test: retrieved from composition only, 79/85 targets), injected as an 8-token prefix + an
adapter before every block, with classifier-free guidance (15% condition dropout). Same 85 held-out
targets, seeds and scoring as Step 37, plus framework compliance (fit_anonymous with the analogue).

**v1 broke generation**: the crystal sentence ends with the analogue's elements ("Sites: 28 (Li:4, P:4,
O:16, Fe:4)") so the model copied them (composition 46.6% at w=2), and zero-init ungated adapters at
lr 1e-3 destabilised training (val loss 0.29 -> 1.48 after epoch 1).
**v2**: framework-only vectors (Sites line anonymised, `export_embeddings.py` `crystal_anon`), tanh-gated
adapters starting closed, lr 3e-4, w = 1 / 1.5. Val loss 0.267 (const 0.269, Step 37 kg 0.253).

| 85 targets, 16 samples | base | no K-Ont | Step 37 prefix | text SG seed | v1 w=1 | **v2 w=1** | v2 w=1.5 | v2 shuffled w=1.5 |
|---|---|---|---|---|---|---|---|---|
| right composition | 96.1 | 93.9 | 92.8 | 83.5 | 87.5 | **94.6** | 93.7 | 92.4 |
| true structure | 39.3 | 41.9 | 42.5 | 36.7 | 29.2 | **43.0** | 40.3 | 38.8 |
| keeps analogue framework | 32.6 | 37.4 | 36.8 | **41.5** | 28.5 | 37.3 | 35.0 | 33.8 |

v2 w=1 vs no K-Ont: true structure +1.1 [-2.1, +4.3], compliance -0.1 [-3.4, +2.9] -> **fails the pre-set
rule**. At matched guidance (w=1.5), correct vs shuffled analogue: +1.5 [-0.4, +3.5] / +1.2 [-0.5, +3.1],
not significant. v2 repairs v1 (+13.8 true structure) and is the best K-Ont arm, but the embedding route
adds nothing significant over plain fine-tuning; text seeding with the analogue's space group gives the
most compliance at a large cost in composition (-11 vs v2).
**Why**: an analogue only helps when it is the right one (Task A: 10/10 when its SG is right, 1/12 when
not), and composition-only retrieval is right for under half the targets, so gains and losses cancel.
The lever is retrieval: K-Ont embeddings to pick the analogue, measured first by how often the chosen
analogue's space group / framework is the true one.

## Step 39 — Retrieval check: can K-Ont pick a better analogue? No (2026-10-15)

`abox/kg_retrieval.py`, no generation. For each KG-test material, candidates = KG train materials with
the same anonymous formula and a different formula (median 39-56 candidates). Pick by: today's
composition rule; K-Ont cosine of the structure-free material vectors (`material_cond_tan`, no structure
lines, so nothing leaks); the same with the untrained encoder; composition first with K-Ont breaking
ties. Scored: pick has the true space group / same framework (fit_anonymous). Paired bootstrap 95% CI.

| % right (SG / framework) | composition | K-Ont | plain encoder | comp + K-Ont ties | random | any candidate |
|---|---|---|---|---|---|---|
| 79 targets unseen by K-Ont | **57.0 / 54.4** | 46.8 / 45.6 | 43.0 / 40.5 | 54.4 / 55.7 | 25.3 / 21.6 | 79.7 / 73.4 |
| 356 targets K-Ont trained on | **54.2 / 52.2** | 45.8 / 44.1 | 50.0 / 47.8 | 54.8 / 52.5 | 26.8 / 24.0 | 86.0 / 77.0 |

K-Ont alone vs composition (unseen): SG -10.1 [-19.0, -1.3], framework -8.9 [-19.0, 0.0] -> worse.
K-Ont tie-break: SG -2.5 [-10.1, +3.8], framework +1.3 [-5.1, +7.6] -> no difference (it changes the
pick on 35/79 targets, 4 wins / 3 losses on framework). K-Ont beats the plain encoder on unseen
targets (+3.8 SG / +5.1 framework), so training adds something, but not enough to beat the
element-by-element chemistry rule.
**Why**: the structure-free material vector carries formula, chemistry and properties, which say little
about which polymorph a composition takes beyond what element substitution already captures. The
ceiling (any candidate right 73-80%) leaves room, but K-Ont's material vectors don't find it.
**Conclusion**: retrieval is not the lever either. Across Steps 37-39 K-Ont's embeddings add no
significant gain to structure generation; K-Ont's value stays where Steps 34-36 measured it (typing,
roles, families, TBox) and in representation (heart check).

## Step 40 — K-Ont injection the generator must follow: it steers, but cannot beat plain fine-tuning (2026-10-16)

`abox/kg_pool.py`, `abox/kg_rerank.py`, `abox/kg_retriever_ft.py`, `abox/kg_condition3.py`.
**Diagnosis of Step 38**: K-Ont's framework vectors separate polymorphs (crystal_anon, within a formula
type: cosine 0.996 same space group vs 0.77 different; nearest neighbour right 86%), but the generator
ignored them: CrystaLLM was pre-trained on Materials Project, so on KG materials it already knows the
answer, and v2's composition-retrieved training analogues taught it to distrust the vector.
**Split** (`kg_pool.py`): generators and retrievers train only on the 3,730 KG materials K-Ont saw; analogue
pool = the same; evaluation on all **902** K-Ont-unseen KG materials with a candidate (vs 79 before).
**Retrieval** (`kg_rerank.py`, gradient-boosted ranker, 5-fold out-of-fold on the 902; `kg_retriever_ft.py`,
encoder fine-tuned on "candidate shares the target's space group", listwise, K-Ont-seen data only):

| ranker, 902 targets | right SG | right framework |
|---|---|---|
| composition rule (Step 38) | 52.7 | 51.3 |
| prompt features (pool popularity, Z) | 59.1 | 53.3 |
| + KG facts | 62.3 | 57.1 |
| + raw K-Ont cosines (Step 39 vectors) | 62.4 | 56.8 |
| + fine-tuned K-Ont retriever | **66.1** | **60.9** |
| + fine-tuned plain-encoder retriever | 67.3 | 61.5 |

Fine-tuned retriever adds +3.8 [1.8, 5.9] over KG facts; K-Ont init vs plain init: -1.2 [-2.9, +0.4].
**Generator**: 6,453 counterfactual CIFs (each training composition substituted into a pool framework of a
different space group, written like the corpus; 60/60 right composition, 59/60 the analogue's SG) +
clean real rows (same-prototype neighbour or own framework vector); gated Deep model, 3 epochs. Val loss
real 0.258 (plain fine-tune 0.267), counterfactual 0.432 -> 0.227. 8 samples, same seeds:

| 902 targets | true structure | found@8 | follows analogue | composition |
|---|---|---|---|---|
| plain fine-tune (const) | **47.5** | **68.3** | 44.4 | 97.0 |
| cf model, no vector | 39.5 | 60.9 | 38.8 | 96.4 |
| cf, K-Ont-ranker analogue (cf_rr) | 44.1 | 58.9 | 50.9 | 95.7 |
| cf, ranker without K-Ont | 42.2 | 55.0 | 52.1 | 96.0 |
| cf, composition-rule analogue | 38.5 | 53.3 | 41.0 | 92.6 |
| cf, random candidate | 22.7 | 36.8 | 24.3 | 90.4 |
| cf, gated (score >= 0.5) | 44.3 | 60.2 | 49.3 | 96.3 |
| cf, half top-1 / half top-2 | 43.3 | 60.6 | 50.6 | 95.8 |
| cf, true-SG analogue (ceiling) | 49.6 | 65.6 | 48.4 | 95.8 |
| plain-encoder vectors, K-Ont-ranker analogue | 44.9 | 56.8 | 53.6 | 94.2 |
| plain-encoder vectors, random candidate | 16.4 | 22.3 | 27.1 | 77.4 |

Pre-set acceptance: cf_rr - const true structure -3.4 [-5.2, -1.6] -> **FAILS**; cf_rr - cf_rand compliance
+26.6 [23.7, 29.5] (true structure +21.4) -> **passes: the K-Ont vector steers the structure**.
Post hoc (designed after cf_none): K-Ont model when the ranker is confident, plain model otherwise:
-1.2 [-2.8, +0.4] at the pre-set 0.5; even on confident targets K-Ont 53.0 vs plain 54.4.
**Why**: the ceiling. With the TRUE framework the conditioned generator reaches 49.6 vs 47.5 -- on Materials
Project materials CrystaLLM already recalls the structure wherever an analogue would be right, so
conditioning it can add at most ~2 points; following a wrong analogue costs more. Plain-encoder framework
vectors steer as well as K-Ont's (44.9 vs 44.1, K-Ont - plain -0.8 [-1.7, +0.1]; retrieved vs random
+28.5 vs +21.4; polymorph separation 88.5% vs 86.1%): the steering comes
from encoding the framework sentence, not from K-Ont's training.

## Step 41 — K-Ont-guided template generator: beats fine-tuned CrystaLLM (2026-10-16)

`abox/kg_template_gen.py`: no neural decoder. The ranker's top-k pool frameworks; the target's elements
placed on their sites (Step 40 substitution, lattice scaled by atomic radii, unrelaxed); right = matches
the reference (StructureMatcher 0.2 / 0.3 / 5). Same 902 targets and tolerances as Step 40.

| found@k | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|
| CrystaLLM fine-tuned (Step 40 const) | 48.3 | 57.0 | 61.2 | 65.2 | 68.3 |
| template, composition rule | 51.3 | 53.7 | 55.8 | 57.6 | 60.8 |
| template, ranker without K-Ont | 56.3 | 62.1 | 63.2 | 66.4 | 68.4 |
| **template, K-Ont ranker** | **60.5** | **64.9** | **66.9** | **69.4** | **71.4** |
| template, plain-encoder ranker | 60.5 | 65.4 | 67.6 | 71.3 | 72.7 |

K-Ont template - CrystaLLM: @1 +12.2 [9.0, 15.4], @3 +5.7 [2.5, 8.8], @8 +3.1 [0.1, 6.0]; vs the
composition-rule template +9 to +12; vs the ranker without K-Ont +3 to +4 (all CI > 0); vs the plain-
encoder ranker 0.0 @1, -1.9 [-3.1, -0.7] @5. **Matched budget of 8** (k templates + 8-k CrystaLLM samples):
3 + 5 = 77.3 vs CrystaLLM x8 68.3, +9.0 [6.9, 11.1] (composition-rule templates +6.5): the two get
different materials right.
**CHGNet relaxation** of the K-Ont ranker's top 3 (fmax 0.1, 300 steps, cell free; 2,611 relaxations,
crash-tolerant pool `abox/robust_pool.py`, no worker lost): found@1 60.8, @2 65.3, @3 67.3 vs 60.5 / 64.9 /
66.9 unrelaxed -- substitution already lands in the right basin; the unrelaxed comparison stands.
**Reading**: KG-trained retrieval + templates is the way the KG beats CrystaLLM on known structures --
not conditioning CrystaLLM (Step 40 ceiling). The gain comes from the KG-trained retriever; starting it from
K-Ont's weights rather than the plain encoder adds nothing at full data (Step 42 tests scarce data).

## Step 42 — Retriever learning curve: K-Ont's weights help only with very little KG supervision (2026-10-17)

`abox/kg_learning_curve.py`: `kg_retriever_ft.py` from K-Ont vs from the plain OnT encoder, on 5-100% of the
2,790 training targets, 3 seeds, the same subset per (fraction, seed) for both; retriever alone, 902
K-Ont-unseen targets; template = top-1 substituted framework matches the reference (unrelaxed).

| training targets | K-Ont: SG / template | plain: SG / template | K-Ont - plain, template [95% CI] |
|---|---|---|---|
| 5% (140) | 52.4 / 49.7 | 49.0 / 47.2 | +2.5 [-0.4, +5.5] (SG +3.4 [+0.5, +6.3]) |
| 10% | 53.5 / 51.0 | 56.3 / 53.7 | -2.6 [-4.8, -0.4] |
| 25% | 57.4 / 54.8 | 59.6 / 57.1 | -2.4 [-4.3, -0.4] |
| 50% | 58.2 / 55.8 | 58.5 / 55.9 | -0.1 [-2.0, +1.9] |
| 100% | 60.5 / 57.9 | 61.7 / 58.9 | -0.9 [-2.5, +0.8] |

K-Ont's starting point is better only at 5% (space group significant), worse at 10-25%, equal from 50%.
K-Ont is steadier across seeds (template per seed within 1.6 points at every fraction; the plain start has
outliers: 49.2 at 10%, 51.6 at 50%). Not a consistent K-Ont advantage for this task.

## Step 43 — One K-Ont model for the ontology AND crystal retrieval: works with a retention loss (2026-10-17)

`abox/kont_framework.py`: K-Ont (Step 36) fine-tuned on the KG relation "this material's framework is that
pool material's" (Step 40 retriever objective), packaged as a K-Ont run (fine-tuned encoder + original role
model, wrapper and concept names) and put through the same `phase5_checks` as K-Ont; retrieval scored as
the template generator's top-1/3 (retriever alone, 902 K-Ont-unseen targets).

| | K-Ont (Step 36) | + retrieval objective | + retrieval + retention (MSE to K-Ont's embeddings of all 10,108 KG/ontology sentences, weight 1) |
|---|---|---|---|
| material typing H@1 | 1.000 | **0.0004** | 0.999 |
| crystal typing H@1 | 0.997 | 0.769 | 1.000 |
| role, no label line (held-out) | 1.000 | 0.944 | 1.000 |
| family, no label line (held-out) | 0.988 | 0.954 | 1.000 |
| TBox MRR / H@1 | 0.969 / 0.938 | 0.969 / 0.938 | 1.000 / 1.000 |
| template found@1 / @3 | -- | 57.8 / 68.4 | 55.0 / 66.5 |

Retrieval-only fine-tuning forgets K-Ont's typing (materials collapse); with retention, one model keeps every
Step 36 criterion (all >= 0.999) and retrieves frameworks at -2.5 [-4.9, -0.2] (@1) / -1.9 [-3.4, -0.4] (@3)
vs the specialist retriever. This is the K-Ont-specific result: a single hyperbolic ontology + KG encoder
that both reasons over the ontology and guides crystal generation.

## Step 44 — Novel cathodes: K-Ont templates match CrystaLLM-large, and together they beat it (2026-10-17)

`abox/novel_template.py`: the 200 novel compositions of Step 28 (KG cathode substitution children, not in
Materials Project), no reference structure, so compared by energy per composition: the lowest CHGNet energy
after relaxation (same fmax 0.1 / 300 steps / predict_structure as `novel_chgnet.py`). Retrievers trained on
composition-only target sentences (`kg_retriever_ft.py --minimal`: name, formula, chemical system, cell -- a
new composition has no computed properties), scoring the novel compositions against the K-Ont-seen pool;
876 relaxations, no worker lost. CrystaLLM-large: best of up to 10 relaxed samples (5 composition prompt
+ 5 parent-space-group prompt), 199 compositions.

| method - CrystaLLM-large best (5 meV/atom tie band) | lower | tie | higher | mean [95% CI], meV/atom |
|---|---|---|---|---|
| K-Ont templates, top 3 | 34 | 126 | 39 | +1.3 [-4.1, +6.4] |
| plain-encoder templates, top 3 | 34 | 113 | 52 | +2.9 [-2.6, +8.0] |
| parent's framework (1 candidate) | 25 | 145 | 25 | -2.8 [-7.7, +1.5] |
| **K-Ont top 3 + CrystaLLM** | **34** | 165 | **0** | **-7.5 [-11.8, -4.0]** |

K-Ont - plain-encoder templates: 26 lower / 156 tie / 18 higher, -1.3 [-4.1, +1.6]; K-Ont - parent: +4.2
[+1.2, +7.9] (the parent is how each composition was made: a strong hand-made baseline). Three retrieved
templates, no neural decoder, match a large crystal LLM's best of ten on new compositions; adding them to
CrystaLLM finds a lower-energy structure for 17% of compositions and never a worse one. CHGNet energies, not
DFT.

## Step 45 — Injection without memorisation: a from-scratch GPT; K-Ont now helps, but the channel is narrow (2026-10-18)

`abox/scratch_gpt.py` (+ `abox/safe_pickle.py`), `abox/kg_condition3.py --base scratch_small --tag _scratch`.
CrystaLLM's training split (`cifs_v1_train.pkl.gz`, Zenodo 10642388, 286.2 MB, md5 54f695b7..., read with a
plain-data-only unpickler) minus every CIF of the 1,004 reduced formulas of all K-Ont-unseen KG materials and
the 200 novel compositions (406 removed of 320,000 scanned) -> 300,000 train / 5,000 val CIFs, 101M tokens.
CrystaLLM-small architecture (25.4M) pre-trained from scratch: 24,661 steps of 16x1024, 4 epochs, 169 min on the
4060 (37.6k tokens/s), val loss 0.220. Step 40's arms fine-tuned from it (same data, seeds, 902 targets x 8):
fine-tune val loss real 0.332 (plain) vs 0.318 (K-Ont; gap 0.014 vs 0.009 on CrystaLLM), adapter gates opened
to |0.11| (stayed ~0 on CrystaLLM).

| scratch base, 902 targets | true structure | found@8 | follows analogue | composition |
|---|---|---|---|---|
| plain fine-tune | 20.6 | 32.5 | 21.9 | 79.3 |
| **K-Ont, K-Ont-ranked analogue** | **22.1** | 31.8 | 25.9 | 79.6 |
| K-Ont, ranker without K-Ont | 21.7 | 31.0 | 27.7 | 80.3 |
| K-Ont, true analogue (ceiling) | 23.3 | 33.6 | 24.5 | 79.8 |
| K-Ont model, no vector | 17.4 | 28.0 | 18.5 | 80.5 |
| K-Ont, random analogue | 11.1 | 17.0 | 14.0 | 69.9 |

K-Ont - plain true structure **+1.5 [+0.5, +2.5] -> the Step 40 pre-set criterion PASSES** on a generator that
cannot recall the answers (it failed on CrystaLLM, -3.4); vs random +11.0 [9.2, 12.8]; vs no vector +4.7
[3.7, 5.8]; K-Ont ranker vs ranker without K-Ont +0.4 [-0.2, +0.9] (n.s.); found@8 -0.7 [-2.5, +1.2] (n.s.).
**Ceiling +2.7 [1.8, 3.7]**: even with the true framework the 25M model follows the analogue in ~25% of
samples -- a 384-d vector says WHICH framework, but the model must still write every coordinate. Removing
memorisation lowers the baseline from 47.5 to 20.6 but does not widen the injection channel. Same 902
materials: K-Ont-guided templates place the atoms directly, 60.5% right at one attempt. **Conclusion for the
paper**: K-Ont knowledge injected into a crystal LLM helps causally but narrowly; the effective use of K-Ont is
retrieval + direct construction (Steps 41, 44).

## Step 47 — Against the standard substitution method (Hautier et al.); oxidation-aware placement adds nothing (2026-10-18)

`abox/kg_substitution.py`: pymatgen's data-mined substitution model (SubstitutionProbability, Hautier et al.
2011) with oxidation states from `Composition.oxi_state_guesses` (77% of targets; others probability 0, ties
by composition similarity). #1: rank the same KG pool frameworks by the most probable stoichiometry-preserving
substitution instead of K-Ont; #3: place elements by that most probable mapping instead of Step 41's order.

| found@k, 902 targets | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|
| **K-Ont ranker** (Step 41 placement) | **60.5** | **64.9** | 66.9 | 69.4 | 71.4 |
| K-Ont ranker, Hautier placement | 60.4 | 65.0 | 67.0 | 69.5 | 71.7 |
| Hautier substitution probability | 52.1 | 60.3 | 64.5 | 68.1 | 70.1 |
| Hautier, Hautier placement | 52.8 | 60.9 | 65.0 | 68.3 | 70.2 |
| composition rule | 51.3 | 53.7 | 55.8 | 57.6 | 60.8 |

K-Ont - Hautier: **+8.4 [5.5, 11.2] @1**, +4.5 [2.0, 7.0] @2, +2.3 [0.0, 4.7] @3, +1.3 [-0.8, 3.4] @5, +1.3
[-0.6, 3.1] @8. Placement: +0.1 at every k (Step 41's order already puts elements on the right sites).
**Reading**: the standard substitution method is a strong baseline once several frameworks are tried, but
K-Ont picks the right framework first far more often -- the answer to "isn't this just substitution?".

## Step 46 — The framework relation trained natively in K-Ont: abilities kept, retrieval weaker (2026-10-18)

`abox/kont_v3fw.py`: Step 36's merged data + 5,045 exist rows {structure-free sentence of a K-Ont-seen
training material, "has the framework of", full sentence of a same-space-group pool material} ->
`train_ont.py` exactly as Step 36 (full, galen, in-batch negatives, batch 32, 3 epochs; 6,876 steps, 154 min).
Retrieval scored with K-Ont's own existential score (role rotation, as phase5 hasStructure).

| | material / crystal typing | role / family (held-out, no label) | TBox MRR | template @1 / @3 |
|---|---|---|---|---|
| K-Ont v2 (Step 36) | 1.000 / 0.997 | 1.000 / 0.988 | 0.969 | -- |
| **K-Ont v3, native relation** | 0.999 / 0.992 | 1.000 / 0.988 | 0.969 | 50.4 / 65.2 |
| K-Ont + fine-tune + retention (Step 43) | 0.999 / 1.000 | 1.000 / 1.000 | 1.000 | 55.0 / 66.5 |
| K-Ont + retrieval fine-tune (Step 40) | (forgets) | | | 57.5 / 68.4 |

v3 - Step 43: @1 -4.5 [-6.9, -2.2], @3 -1.3 [-3.3, +0.8]; v3 - Step 40 K-Ont retriever @1 -7.1 [-9.6, -4.4].
v3 keeps every ontology ability but retrieves frameworks worse: K-Ont's objective contrasts each row with
random in-batch rows (easy), the retrieval fine-tune with candidates of the SAME formula type (the hard
distinction needed). **Design finding**: give K-Ont a new relational skill by a hard-negative fine-tune with
retention (Step 43), not by adding rows to its native objective.

## Step 49 — GALEN (the OnT paper's benchmark): K-Ont keeps prediction, loses some inference (2026-10-18)

`abox/ont_galen_eval.py`. OnT authors' data (Zenodo 17314434, CC-BY-4.0, GALEN_predict.zip / GALEN_inference.zip,
md5-checked, plain JSON, in gitignored `data/ont_bench/`). OnT's own evaluator (sentence mode): lambda chosen on
the task's val.json, test axioms ranked against all 35,501 GALEN concepts. Installed `datasets` returns a Column
object where OnTEvaluator expects a list; the script substitutes a plain-list shim for the evaluator module only.

| | prediction H@1 / H@10 / MRR / AUC (8,618 test axioms) | inference H@10 / MRR / AUC |
|---|---|---|
| OnT-galen (published; K-Ont's starting point) | 0.255 / 0.499 / 0.339 / 0.978 | 0.055 / 0.022 / 0.973 |
| K-Ont v2 (Step 36) | 0.261 / 0.481 / 0.335 / 0.952 | 0.025 / 0.011 / 0.918 |
| K-Ont + framework + retention (Step 43) | 0.255 / 0.486 / 0.333 / 0.955 | 0.023 / 0.010 / 0.934 |
| K-Ont v3 native (Step 46) | 0.254 / 0.473 / 0.327 / 0.954 | 0.023 / 0.010 / 0.906 |

Prediction: every K-Ont keeps OnT's ranking (MRR within 0.004-0.012, H@1 equal); AUC -0.025, from nf3
(existential) axioms (0.961 -> 0.903-0.912). Inference (all nf1, hard even for OnT): MRR and H@10 roughly halve,
AUC -0.04 to -0.07 -- learning the battery KG costs part of GALEN's deductive ranking. H@1 = 0 on nf1 for every
model, OnT included (likely an evaluator artefact on nf1, e.g. the query concept ranking itself first); compare
on MRR / H@10 / AUC. **Reading**: K-Ont extends OnT to a new KG without losing its original ontology's prediction
quality; a GALEN replay term (as Step 43's retention, on GALEN sentences) would be the fix for inference.

## Step 50 — Independent check of the 34 novel cathodes: K-Ont template lower above hull in 32/34 (2026-10-18)

The DFT hand-off zip (`abox/novel_dft_export.py`; the 34 Step 44 compositions where the best K-Ont template was
> 5 meV/atom below CrystaLLM-large's best by CHGNet) was computed by a teammate: energy above the convex hull of
both structures per composition (`data/crystallm/teammate_ehull/*.csv`, summary `data/crystallm/teammate_ehull.json`).
**Method to be confirmed with the teammate** (DFT functional/settings, or another potential) before the paper.

| 34 novel compositions | K-Ont template | CrystaLLM-large |
|---|---|---|
| lower e_above_hull | **32** (1 tie within 0.5 meV) | 1 (LiTiOF3, by 3 meV) |
| median e_above_hull | **0.025 eV/atom** | 0.088 eV/atom |
| <= 0 (on/below hull) | **3** | 1 |
| <= 25 meV/atom | **17** | 5 |
| <= 50 meV/atom (plausibly stable) | **23** | 13 |
| <= 100 meV/atom | 27 | 19 |

K-Ont - CrystaLLM: median -24.7 meV/atom; mean -41.5 [-54.6, -29.4] excluding LiCo2BiO4, which is ~4 eV/atom above
hull for BOTH structures (physically implausible: broken structure or calculation; to recheck). **Caveat:** these 34
were selected because CHGNet favoured the template, so this confirms the CHGNet ranking independently rather than
measuring all 200: an unbiased claim needs the 39 compositions where CrystaLLM won under CHGNet and a sample of the
126 ties (and, for K-Ont-specificity, the plain-encoder templates).

## Step 48 — One answer per material: K-Ont templates + CrystaLLM, picked by CHGNet, beat CrystaLLM alone (2026-10-18)

`abox/kg_pipeline_select.py --subset 300 --steps 40`: a random 300 of the 902 K-Ont-unseen targets (seed 0; all
902 x 11 candidates would take ~15 h at ~10 relaxations/min on the laptop CPU). Candidates: the K-Ont ranker's
top 3 templates + CrystaLLM's samples (Step 40 plain fine-tune); each relaxed 40 steps with CHGNet (fmax 0.1, cell
free); the pick = lowest energy per atom; right = matches the reference (before or after relaxation). 3,267
relaxations, crash-tolerant pool, no worker lost; per-steps cache `data/crystallm/kg_pipeline_energies_s40.json`.

| one answer per material (300) | right |
|---|---|
| CrystaLLM x8, lowest energy | 63.7 |
| CrystaLLM x5, lowest energy | 63.7 |
| K-Ont template top-1, no physics | 61.7 |
| K-Ont templates x3, lowest energy | 61.7 |
| **3 K-Ont templates + 5 CrystaLLM, lowest energy** | **69.3** |
| oracle: any of those 8 right | 79.3 |
| oracle: any of CrystaLLM x8 right | 71.7 |

Pipeline - CrystaLLM x8 (same budget, same selection) **+5.7 [+1.3, +9.7]**; pipeline - template top-1 +7.7
[+3.3, +12.3]; template top-1 - CrystaLLM x8 lowest energy -2.0 [-7.7, +3.7] (n.s.). Energy selection lifts
CrystaLLM from 48.3 (first sample, Step 41) to ~64, so templates alone no longer beat it; the gain is in combining:
K-Ont templates add frameworks CrystaLLM does not produce, and CHGNet picks among them.

## Step 51 — Hard negatives inside K-Ont's own loss: retrieval up, typing destroyed (2026-10-19)

`patches/ont_exist_hard_negatives.patch` (OnT `logical_loss.py`: an optional per-row `hard_neg` filler on exist
rows, contrasted with the same clustering term as the in-batch negatives; data without the field trains as
before) + `KONT_VARIANT=v4hn abox/kont_v3fw.py`: the Step 46 framework rows, 4,780 of them with a hard negative
(a pool candidate of the same formula type, another space group). `train_ont.py` exactly as Step 36 (203 min).

| | material / crystal typing | role / family (held-out) | TBox MRR | template @1 / @3 | right SG @1 |
|---|---|---|---|---|---|
| K-Ont v3, native, random negatives (Step 46) | 0.999 / 0.992 | 1.000 / 0.988 | 0.969 | 50.4 / 65.2 | 53.9 |
| **K-Ont v4, native + hard negatives** | **0.090 / 0.001** | 0.990 / 0.977 | 0.969 | **54.4** / 65.7 | **58.5** |
| K-Ont + fine-tune + retention (Step 43) | 0.999 / 1.000 | 1.000 / 1.000 | 1.000 | 55.0 / 66.5 | 57.2 |

v4 - v3: @1 +4.0 [+1.4, +6.7], SG +4.7 [+1.9, +7.4] -- hard negatives teach the framework relation (v4 = Step 43,
-0.6 [-2.9, +2.0]) -- but material and crystal TYPING collapse: the hard-negative term moves material sentences
away from the class region. GALEN prediction MRR 0.324 / AUC 0.960, inference 0.008 / 0.896. **Reading**: inside
the native objective the hard negatives need a counterweight (lower weight, or type-row replay); as run, the
Step 43 recipe (fine-tune + retention) remains the way to add the relation.

## Step 52 — Retention including GALEN: GALEN restored, battery roles/families lost (2026-10-19)

`abox/kont_framework.py` variant `fw_retain_galen`: Step 43's fine-tune with the retention set extended by 20,000
GALEN concept names held at the ORIGINAL OnT-galen embeddings (`kg_retriever_ft.py --retain-galen 20000`).

| | GALEN prediction MRR / AUC | GALEN inference MRR / AUC | material / crystal typing | role / family | template @1 |
|---|---|---|---|---|---|
| OnT-galen (published) | 0.339 / 0.978 | 0.022 / 0.973 | | | |
| K-Ont + retention (Step 43) | 0.333 / 0.955 | 0.010 / 0.934 | 0.999 / 1.000 | 1.000 / 1.000 | 55.0 |
| **+ GALEN in the retention set** | **0.341 / 0.976** | **0.016 / 0.961** | 0.964 / 0.986 | **0.025 / 0.000** | 55.5 |

GALEN is fully restored on prediction and largely on inference, retrieval is unchanged, but the battery role and
family label checks collapse. Likely cause: the retention batch samples 16 of 30k sentences, two thirds GALEN, so the
KG's class/individual embeddings drift. Step 52b re-runs it with GALEN as a separate, balanced 16-sentence term.

## Step 52b/c — One K-Ont that keeps GALEN, the battery ontology and KG, and retrieves crystal frameworks (2026-10-19)

52b (`fw_retain_galen_bal`): GALEN retention as its own 16-sentence term per step: GALEN fully restored (prediction
MRR 0.339 / AUC 0.977, inference 0.017 / 0.963) but battery role 0.008 / family 0.000 still collapsed -- so the cause
was not the GALEN proportion. The role/family checks score through K-Ont's role rotation, which embeds short
phrases ("belongs to electrode", "Battery role: positive electrode (cathode)", family names) that are in no
retention set; GALEN retention pulls short phrases toward OnT-galen's geometry. 52c (`fw_retain_galen_anchor`,
`kg_retriever_ft.py --retain-anchors`): the 23 relation names and role/family label phrases retained EVERY step.

| | material / crystal typing | role / family (held-out) | TBox MRR | template @1 / @3 | GALEN pred. MRR / AUC | GALEN inf. MRR / AUC |
|---|---|---|---|---|---|---|
| OnT-galen (published) | -- | -- | -- | -- | 0.339 / 0.978 | 0.022 / 0.973 |
| K-Ont v2 (Step 36) | 1.000 / 0.997 | 1.000 / 0.988 | 0.969 | -- | 0.335 / 0.952 | 0.011 / 0.918 |
| K-Ont + retention (Step 43) | 0.999 / 1.000 | 1.000 / 1.000 | 1.000 | 55.0 / 66.5 | 0.333 / 0.955 | 0.010 / 0.934 |
| + GALEN retention (Step 52) | 0.964 / 0.986 | 0.025 / 0.000 | 0.938 | 55.5 / 67.0 | 0.341 / 0.976 | 0.016 / 0.961 |
| + balanced (52b) | 0.988 / 0.983 | 0.008 / 0.000 | 0.938 | 54.3 / 67.0 | 0.339 / 0.977 | 0.017 / 0.963 |
| **+ anchors (52c)** | 0.946 / **1.000** | **1.000 / 0.988** | **0.969** | **54.8 / 66.1** | **0.334 / 0.975** | **0.014 / 0.951** |

52c keeps every battery check (material typing 0.946, the one small loss), crystal retrieval (= Step 43; -2.8
[-5.0, -0.6] vs the specialist retriever), GALEN prediction at OnT's level and recovers a third of the GALEN
inference loss. **The K-Ont result for the paper**: a single hyperbolic encoder for the original ontology (GALEN),
a new domain ontology + KG (battery), and KG-guided crystal retrieval. Design finding: retention must cover the
relation phrases that drive the role rotations, not only the entity sentences.

## Step 53 — K-Ont knowledge as a hard prompt (template-seeded CrystaLLM): worse than the template itself (2026-10-19)

`abox/kg_seeded.py`. Not soft prompting (Steps 37-45 fed learned K-Ont vectors as virtual tokens): here K-Ont
RETRIEVES the template and its CIF header goes in as plain text (retrieval-augmented hard prompt). For each of
the K-Ont ranker's top 3 templates, the target's elements in the template's framework, written in CrystaLLM's
layout; the prompt = everything up to `_cell_formula_units_Z` (atom-type block, space group, cell lengths and
angles, volume, Z); CrystaLLM (Step 40 plain fine-tune) writes the symmetry operators and atom sites, 3 samples
per template. 902 K-Ont-unseen targets; seeded CIFs 99.4% valid, 97.1% right composition.

| found, 902 targets | |
|---|---|
| K-Ont template top-1 (atoms placed directly) | **60.5** |
| CrystaLLM x1 (composition prompt) | 48.3 |
| **seeded with top-1 template x1** | 45.9 |
| seeded with top-1 template x3 | 51.8 |
| seeded with top-3 templates x1 | 53.2 (templates top-3: 66.9) |
| seeded top-3 x3 (9 samples) | 58.1 |
| budget 8: templates x3 + CrystaLLM x5 (Step 41) | **77.3** |
| budget 8: templates x3 + seeded top-3 x1 + CrystaLLM x2 | 74.6 |

Seeded top-1 - template top-1 -14.6 [-17.1, -12.4]; seeded top-1 - CrystaLLM x1 -2.4 [-5.3, +0.3]; budget-8 mix with
seeded samples - templates + CrystaLLM -2.7 [-3.9, -1.7]. With the right space group and cell, choosing the atom
coordinates is still where CrystaLLM goes wrong, and the template already has them. **Conclusion across Steps
37-45 and 53**: K-Ont knowledge pushed INTO a crystal LLM -- as a vector or as text -- adds little; the effective
design keeps them apart: K-Ont chooses templates that are built directly, CrystaLLM generates independently,
and a physics check picks (Step 48, +5.7 over CrystaLLM at the same budget).

Step 53 controls (`--ranker plain|hautier --samples 1`, the same seeding with templates chosen without K-Ont):
seeded top-1 x1 / top-3 x1 = K-Ont 45.9 / 53.2, plain-encoder retriever 47.3 / 55.4, Hautier substitution probability
39.6 / 50.7. As for the templates themselves (Steps 41, 47): KG-trained retrievers choose better seeds than the
standard substitution method; K-Ont and the plain encoder trained the same way are level.

## Step 54 — Ontology ablation: without its TBox axioms K-Ont loses type reasoning, not retrieval (2026-10-19)

`abox/kont_ablation.py`: Step 36's data minus every TBox row (10,962 class-hierarchy type rows, 303 existential
axiom rows); KG typing rows (62,355) and relation rows (5,740) kept. `train_ont.py` exactly as Step 36. Then the
Step 52c one-model recipe from it (`kont_framework.py` variant `fw_anchor_notbox`, `--init kont_notbox`).

| | material / crystal typing | role / family (held-out) | TBox MRR / H@1 | template @1 / @3 | GALEN pred. MRR / AUC | GALEN inf. MRR / AUC |
|---|---|---|---|---|---|---|
| K-Ont v2 (with TBox) | **1.000 / 0.997** | 1.000 / 0.988 | **0.969 / 0.938** | -- | 0.335 / 0.952 | 0.011 / 0.918 |
| **K-Ont without TBox axioms** | 0.641 / 0.639 | 1.000 / 0.977 | 0.313 / 0.188 | -- | 0.339 / 0.960 | 0.010 / 0.941 |
| one-model recipe (52c) from K-Ont | 0.946 / 1.000 | 1.000 / 0.988 | 0.969 | 54.8 / 66.1 | 0.334 / 0.975 | 0.014 / 0.951 |
| one-model recipe from no-TBox K-Ont | 0.025 / 0.835 | 1.000 / 0.988 | 0.403 | 55.3 / 66.7 | 0.343 / 0.977 | 0.018 / 0.962 |

**Reading**: the ontology's axioms are what give K-Ont its type reasoning -- material and crystal typing fall from
~100% to 64% without them (and to 2.5% / 84% after the one-model fine-tune), the hierarchy from 0.97 to 0.31. Battery
role and structure family come from the KG's relation rows and survive. Crystal-framework retrieval and GALEN do not
depend on the battery TBox. So: the Ont in K-Ont = typing and hierarchy reasoning; the KG = roles, families and
retrieval.

## Step 55 — The one-model recipe (52c) is stable across seeds (2026-10-19)

`kont_framework.py` variants `fw_retain_galen_anchor_s1/_s2` (`--seed 1/2`), same evaluations.

| 52c, seed | material / crystal typing | role / family | TBox MRR | template @1 / @3 | GALEN pred. MRR / AUC | GALEN inf. MRR / AUC |
|---|---|---|---|---|---|---|
| 0 | 0.946 / 1.000 | 1.000 / 0.988 | 0.969 | 54.8 / 66.1 | 0.334 / 0.975 | 0.014 / 0.951 |
| 1 | 0.916 / 1.000 | 0.992 / 0.988 | 0.969 | 54.2 / 66.3 | 0.337 / 0.976 | 0.014 / 0.946 |
| 2 | 0.929 / 1.000 | 1.000 / 0.988 | 0.969 | 54.5 / 67.2 | 0.339 / 0.976 | 0.014 / 0.949 |

Every K-Ont criterion holds on all three seeds; material typing 0.92-0.95 is the one consistent small cost;
retrieval 54.5 +- 0.3 at @1, -3.0 +- 0.3 vs the specialist retriever.

## Step 56 — A bigger KG on the laptop, in chunks: more templates, +3.4 structures found at k=3 and 8 (2026-10-19)

`abox/kg_extend.py` + battGPT `scripts/populate_kg_ont.py --ids-file` (new, opt-in; not committed in battGPT): the
battGPT --grow candidate cache minus the 5,000 KG's materials (4,033) minus every evaluation composition (1,004
reduced formulas) = 5,901 new Materials Project materials, built in 3 chunks of <= 2,000 (2.6 M / 2.7 M / 2.4 M
triples, validation 0 errors each, ~45 min per chunk at ~47 materials/min), extracted and verbalised one chunk at a
time (the whole 10,900-material KG would need ~22 GB to extract; the laptop has 15.7 GB), converted to pool rows:
5,267 usable (512 too long for the context, 122 do not rebuild). `abox/kg_ext_eval.py`: same 902 targets, same
retriever (the one-model K-Ont-52c), candidate pools 5,000 KG vs extended.

| 902 targets | 5,000 KG | extended KG | extended - 5,000 [95% CI] |
|---|---|---|---|
| mean candidates per target | 160.4 | 261.1 | |
| some candidate has the true space group | 85.6 | **90.9** | +5.3 |
| K-Ont-52c template found@1 | 54.8 | 54.9 | +0.1 [-1.7, +1.8] |
| found@3 | 66.1 | **69.5** | **+3.4 [+1.7, +5.2]** |
| found@8 | 72.6 | **76.1** | **+3.4 [+1.9, +5.1]** |
| composition rule found@1 / @3 / @8 | 51.3 / 64.1 / 71.4 | 52.8 / 66.5 / 75.4 | +1.4 / +2.4 / +4.0 |

A bigger KG closes a third of the coverage gap and lets templates find more structures within a few attempts;
the first pick does not improve (more candidates are also more look-alikes). K-Ont stays ahead of the composition
rule on the extended pool (@3 69.5 vs 66.5). No K-Ont retraining was needed: the new materials only enter the pool.

## Step 57 — A learned picker over the 8 candidates: no significant gain; misses are near-ties (2026-10-24)

`abox/kg_picker.py`, Step 48's 300 targets and CHGNet energies. Features per candidate: energy (relative, rank),
consensus (other candidates with the same structure), space-group agreement, source, K-Ont ranker score, crystal
system, sites, density. Gradient boosting / logistic regression, grouped 5-fold CV over targets × 5 repeats.

| one answer right (300) | % |
|---|---|
| CHGNet energy (Step 48) | 69.3 |
| most-agreed structure, ties by energy | 67.7 |
| learned picker, gradient boosting | 70.5 (+1.2 [-1.5, +3.9]) |
| learned picker, logistic | 69.9 |
| any of 8 right (ceiling) | 79.3 |

Of the 30 targets the energy pick loses, the right candidate is within 10 meV/atom of the picked one in 17 and within
25 meV in 24: below what a 40-step CHGNet relaxation resolves. A MatterSim re-pick is implemented
(`abox/mattersim_relax.py`, `kg_picker.py --stage refine`) but MatterSim has no Windows build (no compiler, no WSL).

## Step 57b — Third domain, PE malware: K-Ont adds nothing over a complete table of KG facts (2026-10-25)

`malware/kont_malware.py`, orbis-security pe-malware-ontology example (1,000 PE files, 500 malware), the heart
protocol (5 classifiers, stratified 5-fold × 2, Wilcoxon). Encoder context raised to 512 tokens for all encoders
(opt-in `ONT_MAX_SEQ`, `patches/ont_max_seq_env.patch`; 90 % of file sentences exceed 256 tokens otherwise).
Raw KG facts as a table: AUC 0.908–0.947. raw + K-Ont vs raw + OnT: +0.001 to +0.004 (significant only for the MLP);
K-Ont alone vs untrained encoder +0.02–0.03 (4/5 significant); K-Ont alone vs OnT concept groups −0.004 to −0.034.
Lesson: KG training improves the embedding, but a predictor gains only when its input lacks the graph's information.

## Step 58 — Template editor: CrystaLLM that rewrites a K-Ont template; fails its criterion (2026-10-25)

`abox/template_editor.py`, design `docs/TEMPLATE_EDITOR.md`. ~118 k (compact template draft → true CIF) pairs from
CrystaLLM's training split (evaluation compositions removed), half nearest-formula, half random same-formula
templates; fine-tuned from CrystaLLM-small and from the Step 45 scratch GPT (2 epochs each). Two scoring bugs fixed
before reading results: the editor never learned to stop (no end marker in training) → cut at the cell composition;
it writes CrystaLLM's indented CIF layout → whitespace collapsed as `reference_from_text`.

| 902 targets | @1 | @8 |
|---|---|---|
| K-Ont template | 60.5 | 71.4 |
| editor from CrystaLLM-small | 22.1 | 33.9 |
| editor from scratch GPT | 11.4 | 18.7 |

Where the template was right (479), the editor kept it right in 137; where wrong, it fixed 62. As extra candidates:
3 templates + 3 CrystaLLM + 2 editor 75.7 % any-of-8 vs 77.1 % for 3 + 5. Pre-set criterion (beat the template at @1)
fails.

## Step 59 — Oxidation-state aware site assignment: no gain (2026-10-26)

`abox/kg_os_template.py`: template oxidation states by bond valence (BVAnalyzer) on its real structure; target by
pymatgen's charge-balanced guesses (top 5); every stoichiometry-preserving element mapping scored by sign mismatch,
charge difference and ionic-radius mismatch; ties keep the old rule; cell scaled by atomic or ionic radii. Same 902
targets and K-Ont top-8, both rules built by the same code (a first run compared against an incomplete Step 41 cache
and showed a spurious +7.2; corrected).

| found@k | @1 | @3 | @8 |
|---|---|---|---|
| Step 41 rule (amount, then electronegativity) | 60.5 | 66.9 | 71.4 |
| oxidation-state aware | 60.3 | 67.0 | 71.7 |
| difference [95% CI] | -0.2 [-0.7, +0.2] | +0.1 [0.0, +0.3] | +0.3 [0.0, +0.8] |

556 of 6,553 placements change (59 right before, 58 after). Ionic and atomic cell scaling give identical matches
(StructureMatcher rescales volume). The simple rule is already chemically consistent.

## Step 60 — K-Ont as a checker of CrystaLLM samples: small gain without physics only (2026-10-26)

`abox/kont_checker.py`: each of the 8 `const` samples gets its structure lines written into the target's KG
description; K-Ont-52c scores it against the target's structure-free description (its trained relation).

| re-ordering CrystaLLM's samples (902) | @1 | vs CrystaLLM order |
|---|---|---|
| CrystaLLM order | 48.3 | |
| K-Ont checker | 50.7 | +2.3 [-0.1, +4.8] |
| untrained-encoder checker | 47.7 | -0.7 |
| space-group rule (K-Ont template's SG first) | 51.9 | +3.5 [+1.7, +5.4] |

With CHGNet: among the checker's top 4 62.7 vs all 8 63.7 (n.s.). Knowledge can steer which sample comes first; a
physics pick remains the better selector.

## Step 61 — Staged pipeline with provenance and a stage-wise ablation (2026-10-26)

`abox/kont_pipeline.py` (stages validate / ablation / report). Validation for every candidate before relaxation:
composition, no clash (pair distance ≥ 0.6 × sum of atomic radii), volume per atom 0.4–4 × the mean atomic volume.

| 300 targets, one answer | right | any candidate right | vs CrystaLLM x8 + CHGNet |
|---|---|---|---|
| A CrystaLLM first sample | 47.3 | 47.3 | -16.3 |
| B CrystaLLM x8 + CHGNet | 63.7 | 71.7 | — |
| C + K-Ont retrieval (3 templates + 5 CrystaLLM) | 69.3 | 79.3 | +5.7 [1.3, 9.7] |
| D + validation filter | 69.3 | 79.3 | +5.7 |
| E + knowledge tie-break within 5 meV/atom | 70.0 | 79.3 | +6.3 [2.0, 10.7] |
| E' + knowledge tie-break within 10 meV/atom | 70.7 | 79.3 | +7.0 [2.3, 11.3] |
| K-Ont template top-1 alone | 61.7 | 61.7 | -2.0 |

Validation rejected 288 of 2,367 candidates (260 clashes) — 11 of them right (the volume check is strict for some
chemistries). `--stage report --target <mp-id>` writes a ranked candidate table with provenance
(`data/crystallm/kont_pipeline_reports/`).

## Step 62 — Is the hyperbolic space meaningful? Geometry checks + Poincaré maps (2026-11-02)

The guide asked to *see* K-Ont's hyperbolic space and verify that individuals sit in it with the right meaning.
`abox/hyperbolic_proof.py` (checks, `.venv`) + `abox/hyperbolic_plots.py` (figures, `.venv-crystallm`) ->
`data/hyperbolic_proof/`. K-Ont = the 5,000-material v2 run (Step 36; no family or role line in any sentence);
control = the model it started from, OnT-MiniLM-L12-galen. Ball radius 19.6 (c = 0.0026); "d0" = hyperbolic
distance from the origin; everything held-out unless stated.

| Check | Before (OnT-galen) | **K-Ont** |
|---|---|---|
| TBox axioms with the child farther from the centre than its parent | 12 / 16 | **16 / 16** |
| Spearman, ontology depth vs d0 (trees + individuals) | 0.67 | **0.81** |
| Typing, top class by OnT's score: materials / crystals / elements | 0.0 / 1.0 / 0.98 | **1.0 / 0.997 / 1.0** |
| Crystal → own family, plain distance to the 9 family classes (86 held-out; majority 0.47) | 0.30 | **0.95** |
| Crystal → own family, via the learned "has structure family" rotation | — | **0.988** (balanced 0.997) |
| Material → own role (396 held-out; majority 0.84): plain distance / rotation | 0.57 / — | **0.89 / 1.00** |
| 10 nearest labelled crystals share the family (chance 0.33) | 0.85 | **0.95** |
| 10 nearest labelled materials share the role (chance 0.71) | 0.87 | **1.00** |
| Concept trees: Spearman(shortest path, hyperbolic distance), 88 pairs | 0.43 | **0.83** |
| Concept trees: MAP of rebuilding the 16 subclass edges from distances (random 0.24) | 0.40 | **0.94** |

Median d0: tree roots (structure family, battery role) 11.5–11.8 → families / roles 14.3 → leaf families 16.7 →
elements 18.5, materials 18.8, crystals 19.0. In the base model materials (13.1–15.0) overlap the leaf families
(12.4–13.9) and the family / role level (12.4–14.1), and type classes sit at the very centre; K-Ont puts every
individual (min 18.1) outside every class (max 16.9). Caveat: "individual farther than its type" also holds for the base model (it is not discriminative); the
TBox order, depth correlation, branch and graph checks are.

Maps (`fig_poincare_disk.png` true scale, `fig_poincare_zoom.png` radius axis 10–20): each point keeps its exact d0;
only the angles are fitted so 2-D hyperbolic distances match the model's pairwise distances (2,948 points: all
classes, elements, family-labelled crystals, role-labelled materials, 600 unlabelled materials). Pairwise distance
Spearman 0.82 (base 0.72), but 10-NN preserved in 2-D only 3% — the map is an illustration; the table is the proof.
In the K-Ont map cathodes and anodes lie on separate arcs and each family has its own sector at the rim, beneath its
class; in the base map everything sits in one clump. Also `fig_depth.png` (d0 per level) and
`fig_family_confusion.png` (86 held-out crystals, one NASICON → olivine error).

## Step 63 — 30k generation: P1 formulas for the 31 Li-oxide systems + P8 CrystaLLM pilot (2026-11-02)

Goal: 30,000 CIFs (generation only; relaxation and screening are not ours) over the 31 systems Li + 1–5 of
{Al, Fe, Mn, Ni, V} + O. The full run will be on the workstation.

**P1** `abox/gen30k_compositions.py` -> `data/gen30k/compositions.json`. Formulas in lowest terms with every element of
the system, ≤ 30 atoms per formula unit, Li ≤ 8, other metals ≤ 8 / 6 / 4 (ternary / quaternary / larger), Li 15–75%
of the cations, and charge balance with O²⁻ and Li⁺, Al³⁺, Fe²⁺/³⁺, Mn²⁺/³⁺/⁴⁺, Ni²⁺/³⁺, V³⁺/⁴⁺/⁵⁺ (mixed valence
allowed). Each tagged with its anonymous formula, the number of the 10,267 pool materials that share it, and how many
of those are oxides with O on the same-count site. Up to 150 per system, oxide-template formulas first, then fewer
atoms, Li fraction near 0.42. `--stage mp-flag` (battGPT venv) tags formulas already in Materials Project.

| Systems | valid formulas | selected | with an oxide template | already in MP |
|---|---|---|---|---|
| 5 ternary | 17–217 each | 563 | 301 | 111 |
| 10 quaternary | 404–1,054 | 1,500 | 1,458 | 118 |
| 10 quinary | 1,042–1,947 | 1,500 | 1,500 | 0 |
| 5 senary | 3,095–4,563 | 750 | **0** | 0 |
| 1 septenary | 5,390 | 150 | **0** | 0 |

4,463 formulas -> ~6.7 CIFs per formula for 30k. Li-Al-O has only 17 valid formulas (Al is fixed at 3+), so its
quota needs many structures per formula. Senary and septenary have no template at all: P3 (mixed-site templates)
is required for them to get any template-based structures.

**P8 pilot** `abox/gen30k_pilot.py` (KG fine-tuned CrystaLLM `const`, 10 formulas × 8 samples per system,
prompt = formula × Z, Z ∈ {1, 2, 4} with ≤ 40 atoms; laptop RTX 4060):

| System | parsed | right composition | + no clash < 0.5 Å | unique valid / formula | s / sample | valid unique CIFs / h |
|---|---|---|---|---|---|---|
| Li-Fe-O | 76/80 | 71 | 69 | 5.5 | 0.31 | ~8,000 |
| Li-Al-Fe-Mn-Ni-O | 71/80 | 58 | 51 | 5.0 | 0.48 | ~4,700 |

CrystaLLM is cheap: even all 30k from CrystaLLM would be ~4–7 GPU-hours on the laptop. The run's cost is in the
templates' substitution and the duplicate check, not in sampling. Next: P2 (template lookup for new formulas with the
composition-only K-Ont retriever), P3 (mixed-site templates), P4–P7.

## Step 64 — 30k generation P2: K-Ont-ranked templates for the P1 formulas (2026-11-06)

`abox/gen30k_templates.py` (stages cands / score / build) -> `data/gen30k/templates/<system>/*.cif` +
`templates_manifest.json`.

- **Candidates**: the 10,267-material pool (all 5,000 KG + 5,267 MP extension); same anonymous formula with O on the
  same-count site ("oxide templates"), else any same-pattern template (flagged `non_oxide`). 3,338 of the 4,463 P1
  formulas have one (3,226 oxide, 112 non-oxide); 61,969 (formula, template) pairs. None for the 900 senary /
  septenary formulas -> P3.
- **Ranker**: composition-only query (name, formula, chemical system, cell sites; Step 44 form) against each
  template's full sentence. Two retrievers trained for this (`kg_retriever_ft.py --minimal --save`, 9 min / 6 min):

  | composition-only retriever | top-1 template has the true space group (902 test materials) |
  |---|---|
  | one-model recipe with retention (52c flags) `data/runs/kont_fw_minimal` | 56.2% |
  | **K-Ont, no retention** `data/runs/kont_fw_minimal_plain` (used) | **61.1%** |
  | Step 44 minimal retriever (not saved) | 61.4% |

  Retention costs ~5 points here, as in Step 52 (57.0 vs 60.9); for generation the better ranker is used.
- **Build**: Steps 41 / 61 substitution in K-Ont order (top 12 scored), until 5 distinct valid templates per formula:
  right composition, O on O sites, no atoms < 0.5 Å apart, not a StructureMatcher duplicate. 7.5 min, one process.

**10,166 template CIFs** (3.0 per formula); rejected only as duplicates (6,901). Per system: ternary 41 (Li-Al-O) –
289; quaternary 399 – 556; quinary 385 – 445; senary / septenary 0.

## Step 65 — 30k generation P3: mixed-site templates, backtested (2026-11-06)

Design: `docs/GEN30K_P3_MIXED_SITE.md`; code `abox/gen30k_mixed.py` (stages hosts / backtest / plan / score / build).
A host is a known single-metal Li–M–O oxide; its cell is enlarged (most compact Hermite-normal-form supercells) and the
system's metals are spread over its metal sites, Li and O fixed. Orderings ranked by Ewald energy with one average
oxidation state per element; E = qᵀFq with F computed once per supercell from unit charges (checked equal to pymatgen's
`EwaldSummation` on a NiMn LiCoO₂ supercell: −462.5858 both); 32–64 random starts + greedy pair swaps.

**Hosts**: 254 (E_hull ≤ 0.05, primitive ≤ 24 atoms, lowest energy per formula + space group); ratios LiMO₂ 34,
Li₂MO₃ 25, Li₂MO₂ 14, LiM₂O₄ 13, LiM₃O₄ 12, Li₇M₅O₁₂ 11 …

**Backtest** (acceptance fixed before: Ewald > random at k = 3). The pool's known multi-metal Li–M–O oxides
(≤ 48 atoms) with a same Li : M : O host: 771, 657 scored. Each rebuilt from its 5 lowest-energy same-ratio hosts,
3 supercell shapes, 10 orderings; right = StructureMatcher 0.2 / 0.3 / 5° vs the known structure, unrelaxed.
3 workers, 43 min.

| found@k (657 known oxides) | Ewald-ranked | random ordering | Ewald − random [95% CI] |
|---|---|---|---|
| 1 | **15.2** | 6.4 | **+8.8 [6.2, 11.3]** |
| 3 | **18.9** | 11.4 | **+7.5 [5.2, 9.9]** |
| 10 | 21.5 | 20.1 | +1.4 [−0.6, 3.5] |
| any candidate | 24.5 | 26.0 | |

Accepted. The electrostatic ranking puts the real ordering first 2.4× as often as chance; with enough candidates random
catches up (same candidate space), so the ranking matters for the few kept per formula. Ceiling ~25%: the rest of the
known multi-metal oxides are not an ordering of any same-ratio single-metal host in the pool.

**Generation**: host-first formulas for the 26 systems with ≥ 2 metals — every split of a host supercell's metal sites
(≤ 48 atoms, every metal ≥ 1) that charge-balances; most even split first, round-robin over host ratios, ≤ 200 per
system (137 – 9,662 possible) → 5,074 formulas. P2's composition-only K-Ont retriever ranks the 213 hosts that can
carry them; build = top 2 hosts × 3 lowest-Ewald distinct orderings (3 workers, 5.2 min).

**15,334 mixed-site CIFs**: senary / septenary 692 – 978 per system (none before), quinary 474 – 821, quaternary
287 – 732. With P2: ~25,500 structures before CrystaLLM; ternaries (Li-Al-O 41, Li-Ni-O 158, Li-Fe-O 162, Li-V-O 257,
Li-Mn-O 289) are left for CrystaLLM (P4).

## Step 66 — 30k generation P4–P7: CrystaLLM top-up, selection, release (2026-11-06)

Code: `abox/gen30k_crystallm.py` (P4 + P5 checks), `abox/gen30k_package.py` (P6 select / mpflag, P7 release).

**P4 CrystaLLM** (KG fine-tuned small model `kgcond3_const.pt`, zero conditioning vector, as in the P8 pilot) fills
each system to 970 after P2 + P3: rounds of 8 samples per formula, Z rotating over 1 / 2 / 4 (≤ 40 atoms), batches of
24 equal-length prompts (64 runs out of memory on the 8 GB laptop GPU). P5 on every sample: parses, right reduced
formula, no atoms < 0.5 Å apart, not a StructureMatcher (0.2 / 0.3 / 5°) duplicate of any template, mixed-site
template or earlier sample of the formula. 20,464 samples → 5,814 kept (28%); no system short. Ternaries need the most
(Li-Al-O: 17 formulas, 24 rounds, 2,368 samples for 929); 10 quaternary-or-larger systems needed none.

**P6 select**: per system ≤ 970; within a formula the knowledge sources are interleaved best-first (template rank,
host rank × Ewald rank), CrystaLLM after; formulas round-robin. P2 and P3 had never been compared with each other:
87 template / mixed-site duplicates removed (0–15 per system), leaving 12 systems 2–15 short, topped up by a second
CrystaLLM pass (target 970 + duplicates) and reselected. Space groups: SpacegroupAnalyzer, symprec 0.1, unrelaxed.
Materials Project flag: 265 of the 7,985 formulas already have an MP entry (1,822 CIFs); the rest are new compositions.

**Release** (`data/gen30k/release/`, not committed: 30,070 CIFs, `manifest.csv`, `README.txt`; zips per system +
`G025_gen30k_all.zip`, 25 MB): **30,070 CIFs, exactly 970 in each of the 31 systems**, 7,985 formulas, 115 space groups.

| Source | CIFs | Median atoms | P1 share |
|---|---|---|---|
| K-Ont template (P2) | 9,816 | 32 | 11% |
| Mixed-site template (P3) | 14,443 | 32 | 65% |
| CrystaLLM (P4) | 5,811 | 20 | 17% |

| Elements | Templates | Mixed-site | CrystaLLM |
|---|---|---|---|
| 3 (5 systems) | 907 | — | 3,943 |
| 4 (10) | 4,883 | 3,768 | 1,049 |
| 5 (10) | 4,026 | 5,527 | 147 |
| 6 (5) | — | 4,178 | 672 |
| 7 (1) | — | 970 | — |

81% knowledge-guided (24,259), 19% CrystaLLM. Mixed-site cells are mostly P1 because a few metals ordered on a
supercell break the host symmetry, as expected before relaxation. Relaxation / screening is downstream (not ours).
Whole run on the laptop: P2 7.5 min, P3 5.2 min, P4 ≈ 1.5 h, P6 2 × 17 min, P7 ≈ 15 min.

## Step 67 — 30k set: bond-length check finds the P5 check too lax (2026-11-06)

P5 only rejected atoms < 0.5 Å apart. Checked afterwards against real data: in the 451 Materials Project Li–M–O oxides
of the pool, the shortest cation–O bond is ≥ 1.71 Å in 95% (1st percentile 1.62), O–O ≥ 2.52 Å, cation–cation ≥ 2.43 Å.
Floors cation–O 1.70, O–O 2.30, cation–cation 2.30 Å: real structures pass 92.5%.

| Source | CIFs | Pass | Pass after ≤ 10% isotropic stretch | Median stretch needed |
|---|---|---|---|---|
| Mixed-site template | 14,443 | **92.7%** | 100% | 0.91 |
| K-Ont template | 9,816 | 28.8% | 50.7% | 1.10 |
| CrystaLLM (small, fine-tuned) | 5,811 | **2.0%** | 4.3% | 1.56 |
| All | 30,070 | 54.3% | 65.4% | 0.97 |

By system size: ternaries 12.8% (mostly CrystaLLM), quaternary 56.8%, quinary 55.6%, senary 80.4%, septenary 94.0%.
Mixed-site structures look like real ones (host Li and O positions kept, only metals swapped). Templates fail when the
framework comes from other chemistry (short B–O / P–O-type bonds kept after substitution; atomic-volume scaling is
isotropic and cannot fix local bonds). CrystaLLM-small writes overlapping coordinates for these new compositions (median
closest pair 1.22 Å, Li–O). The earlier held-out accuracy (Step 47) did not show this because StructureMatcher
normalises volume. The release (Step 66) is not fit to hand over as is; per-CIF results in data/gen30k/bondcheck.json.

## Step 68 — 30k set v2: bond-checked refill without CrystaLLM (2026-11-07)

Fix for Step 67. One shared check, `gen30k_compositions.physical`: shortest cation–O ≥ 1.70 Å, O–O ≥ 2.30 Å,
cation–cation ≥ 2.30 Å (the real-oxide floors of Step 67), after at most a 10% isotropic stretch of the cell (the
atomic-volume estimate is that rough; local distortions are not fixed by it). Applied inside every build, recorded per
CIF as `cell_stretch`. CrystaLLM-small dropped (2% pass). v1 outputs kept in `data/gen30k/_v1/`.

- **P2 templates**: K-Ont candidates kept per formula 12 → 30; 5,919 pass (12,435 rejected for short bonds, 5,334 duplicates).
- **P3 mixed-site**: 400 formulas per system (was 200), top 3 hosts (was 2) × 3 orderings; 38,484 pass.
  Li-Al-Fe-O and Li-Al-Ni-O (few charge-balanced ratios with Al³⁺) rebuilt with 10 hosts × 4 orderings → 1,067 / 1,061.
- **Ternaries, host substitution** (new): every single-metal Li–M′–O host whose ratio charge-balances with the
  system's metal, M′ → M, primitive cell, volume scaled; 317 built.
- **P6/P7**: same selection (knowledge sources interleaved best-first, round-robin over formulas, cross-source dedup).

**Release v2: 26,193 CIFs**; 970 in each of the 26 systems with ≥ 2 metals; ternaries below quota (accepted):
Li-Al-O 50, Li-Ni-O 166, Li-Fe-O 168, Li-V-O 279, Li-Mn-O 310. 10,675 formulas, 103 space groups; 286 formulas
(1,170 CIFs) already in Materials Project. Re-check of the released set: **100% pass** the floors (real MP oxides 92.5%).

| Source | CIFs | Median atoms | P1 share | Stretched |
|---|---|---|---|---|
| Mixed-site template | 21,375 | 38 | 64% | 7% |
| K-Ont template | 4,595 | 28 | 14% | 46% |
| Host substitution | 223 | 12 | 5% | 6% |

| Elements | Templates | Mixed-site | Host subst. |
|---|---|---|---|
| 3 (5 systems) | 750 | — | 223 |
| 4 (10) | 2,978 | 6,722 | — |
| 5 (10) | 867 | 8,833 | — |
| 6 (5) | — | 4,850 | — |
| 7 (1) | — | 970 | — |

Every CIF now comes from a real framework (no generative-model coordinates). Times: template score + build ≈ 25 min,
mixed score + build 18.5 + 3 min, select ≈ 17 min, release ≈ 15 min.

## Step 69 — Audit: what does K-Ont's ranking contribute to the 30k set? (2026-11-11)

Question: in the 30k set K-Ont only *ranks* real frameworks (templates in P2, hosts in P3). Does that ranking pick
better structures than a random or a rule-based pick? Script `abox/gen30k_audit.py`, outputs in `data/gen30k/audit/`.

**1. Bond validity by K-Ont rank** (`--stage bonds`, 10,166 v1 template CIFs). Pass rate of the real-oxide floors
(after ≤ 10% stretch): rank 1 51.7%, rank 2 49.3%, rank 3 49.8%, rank 4 44.4%, rank 5 50.7%, rank 6+ 53.2%.
K-Ont's rank does not predict whether the substituted structure has sane bond lengths.

**2. Host choice on known materials** (`--stage hosts`, 92 known multi-metal Li–M–O oxides with ≥ 2 hosts of which
some but not all give the true structure; Step 65 backtest data).

| Host picked by | Right host first | In top 3 |
|---|---|---|
| K-Ont | 46.7% | 87.0% |
| Random | 42.9% | — |
| Lowest host E_hull | 65.2% | 84.8% |

K-Ont − random +3.9 [−5.2, +13.1] (not-in-training subset, 82: +6.1 [−3.5, +15.8]). Rank fusion of the two gives
no gain over the hull rule alone.

**3. How often K-Ont selects anything.** Mixed-site: 9,261 formulas, median 3 hosts; the build takes the top 3,
so K-Ont changes the outcome only for the 3,684 formulas (40%) with ≥ 4 hosts. Templates: 3,338 formulas, median 5
candidates, 1,764 with ≥ 5.

**4. Relaxed energy, same formula** (`--stage table`, `--stage report`). CHGNet relaxation (fmax 0.1, ≤ 300 steps)
of several candidate frameworks per formula: K-Ont's first 4, the lowest-E_hull one, 3 random; 400 template formulas
(2,821 structures) and 300 mixed-site formulas with ≥ 4 hosts (2,014 structures); 3.6 h on the laptop GPU.
E above hull against 2,566 Materials Project entries (GGA/GGA+U) of Li-Al-Fe-Mn-Ni-V-O. Tie = 5 meV/atom.

| | Templates (400) | | | Mixed-site (300) | | |
|---|---|---|---|---|---|---|
| Pick | K-Ont | Lowest E_hull | Random | K-Ont | Lowest E_hull | Random |
| E_hull ≤ 0.1 eV/atom | **51.8%** | 41.0% | 43.3% | **83.3%** | 72.0% | 79.3% |
| Median E_hull (eV/atom) | 0.097 | 0.119 | 0.111 | 0.076 | 0.082 | 0.078 |
| Median energy drop on relaxing (meV/atom) | 144 | 244 | 180 | 32 | 61 | 33 |
| Median volume change | 6.9% | 10.1% | 7.6% | 2.6% | 8.2% | 2.9% |

Paired, lower relaxed energy (wins − losses, % of formulas where the picks differ):
- Templates: K-Ont vs random 167–99, 94 ties, **+18.9 [10.0, 27.5]**; K-Ont vs hull rule 179–97, +22.0 [13.2, 30.4];
  hull rule vs random +0.8 [−7.5, 9.2].
- Mixed-site: K-Ont vs random 68–20, 73 ties, **+29.8 [19.3, 39.8]**; K-Ont vs hull rule 115–56, +21.2 [11.9, 30.2];
  hull rule vs random −7.4 [−16.7, 1.9].
- Ewald ordering vs a random ordering on the same host: lower 130, higher 13, tie 157 of 300.
- Best of all relaxed candidates: 69.5% (templates) and 89.3% (mixed) under 0.1 eV/atom.

**Reading.** K-Ont's first pick relaxes to a lower energy than a random or lowest-E_hull pick, in both sources, with
intervals clear of zero. The energy margin is small (median 2 meV/atom) and the stable-share gain is +8.5 points
(templates) and +4 points (mixed) over random. The hull rule, which looked best in test 2, is not better than random
on energy: test 2 scores "same framework as the known compound", test 4 scores energy of new compositions.
A 52-formula first run of test 4 had pointed the other way (−12 [−38, +12]); it was too small.
Weak points that stay: rank is blind to bond validity (1), K-Ont decides nothing for 60% of mixed formulas (3),
and template structures move a lot on relaxation (144 meV/atom, 7% volume), so the released template CIFs are
starting points, not relaxed structures.

## Step 70 — Stronger selection: K-Ont proposes, CHGNet picks (2026-11-11)

Same energy table as Step 69, no new relaxations. Script `abox/gen30k_rerank.py` → `data/gen30k/audit/rerank_report.json`.
Rankers compared on the same candidates per formula; learned rankers are 5-fold cross-validated with folds split by
formula. Stable = relaxed E_hull ≤ 0.1 eV/atom.

| Ranker (what it needs) | Templates: stable, top 1 | best of top 3 relaxed | Mixed: stable, top 1 | best of top 3 relaxed |
|---|---|---|---|---|
| Random | 43.2% | — | 75.1% | — |
| Lowest E_hull | 41.2% | 57.5% | 75.0% | 88.0% |
| K-Ont (as built) | 51.7% | 62.7% | 83.3% | 88.3% |
| Boosted trees on K-Ont score, E_hull, stretch, size | 56.8% | 67.0% | 87.3% | 88.7% |
| CHGNet energy before relaxation (one single-point) | **63.2%** | 68.0% | 84.7% | 88.3% |
| Boosted trees + that energy | 63.0% | 68.2% | **88.0%** | 89.3% |
| Best candidate (ceiling) | 69.5% | | 89.3% | |

Against K-Ont's pick (stable share, points): single-point energy +11.5 [8.0, 15.2] templates, +1.3 [−1.3, 4.0] mixed;
boosted trees +5.0 [1.5, 8.5] and +4.0 [1.3, 6.7]; boosted trees + energy +11.2 [7.8, 14.8] and +4.7 [2.0, 7.3].
Relaxing K-Ont's top 2 / 3 / 4 and keeping the lowest: 60.0 / 62.7 / 64.8% (templates), 86.0 / 88.3 / 88.7% (mixed).

K-Ont as proposer, equal budget: best relaxed of K-Ont's top 3 against best of 3 random candidates, same formula —
templates (280 formulas) lower 79, higher 59, tie 142, +7.1 [−1.1, 15.4], stable 69.3% vs 67.1%;
mixed (148) lower 20, higher 8, +8.1 [1.4, 14.9], stable 91.2% vs 90.5%.

**Reading.** The cheapest strong change is to keep K-Ont as the proposer and let CHGNet choose: one single-point
energy per candidate lifts the template stable share from 51.7% to 63.2%, and relaxing the top 3 reaches 68%, next
to the 69.5% ceiling of this candidate pool. For mixed-site the small learned re-ranker is enough (83.3% → 87.3%).
K-Ont's advantage is in the first pick; once three candidates are relaxed, a random three do almost as well, so the
remaining gap to close is in the candidate pool (frameworks and site assignment), not in the ranking.
Caveats: the candidate pool holds K-Ont's top 4 plus 4 others, so "share that is the best candidate" favours K-Ont
and is not quoted; stability is CHGNet against the MP hull, not DFT; 320 template candidates outside K-Ont's kept
top 30 have no score.

Next: apply this selection to the release (single-point every candidate, relax the top 3, keep the lowest) and
report the stable share of the rebuilt set.

## Step 71 — CrystaLLM-large as a second proposer for the 30k compositions (2026-11-12)

Step 68 dropped CrystaLLM on the small KG-fine-tuned model (2% bond pass). Step 70 says the candidate pool is the
limit, so the published large model (`crystallm_v1_large`, 201.7M parameters, already on disk) was tested on formulas
of the Step 69 table. `abox/gen30k_large.py`: 5 samples per formula (prompt = formula × Z, ≤ 40 atoms, no space
group, temperature 0.8, top-k 10), same bond floors (≤ 10% stretch), duplicates removed, CHGNet relaxation as in
Step 69. Test fixed before the run: CrystaLLM-large returns to the pipeline if best of (K-Ont top 3 + CrystaLLM) has
a higher stable share than best of K-Ont top 3 with the 95% interval clear of zero.

| | Template formulas (120) | Mixed-site formulas (20) |
|---|---|---|
| Samples | 600 | 100 |
| Parses / right composition | 95.8% / 93.2% | 77.0% / 62.0% |
| Passes bond floors (without stretch) | 20.5% (17.7%) | 7.0% (6.0%) |
| Kept (passes and distinct) | 10.7% | 2.0% |
| Formulas with ≥ 1 kept sample | 38.3% | 10.0% |
| Seconds per sample (RTX 4060) | 16 | 97 |

Stable share (relaxed E_hull ≤ 0.1 eV/atom), same formulas:

| | Templates (120) | Mixed (20) |
|---|---|---|
| CrystaLLM-large, best of 5 samples | 21.7% | 10.0% |
| K-Ont first pick | 48.3% | 75.0% |
| K-Ont top 3 relaxed | 60.8% | 80.0% |
| K-Ont top 3 + CrystaLLM-large | 63.3% | 80.0% |

Top 3 + CrystaLLM − top 3: **+2.5 [0.0, 5.8]** (templates), 0.0 (mixed). Where both exist (46 template formulas):
CrystaLLM lower 6, K-Ont top 3 lower 22, tie 18.

**Reading.** The large model is far better than the small one (20.5% vs 2% bond pass) but repeats itself (half of
the passing samples are duplicates) and gives a usable structure for 38% of template formulas. Alone it reaches
21.7% stable against 48.3% for K-Ont's single pick. Added to K-Ont's top 3 it rescues 3 of 120 formulas; the
interval touches zero, so the fixed test is **not met**. For mixed-site cells (33–48 atoms, 4–7 elements) it gives
almost nothing and overflows the 8 GB GPU (97 s per sample); generation was stopped after 20 of the planned 80
mixed formulas, so that column is a small sample.
Decision: CrystaLLM-large is not a default proposer for this chemical space. On known materials it does add to
K-Ont (one answer on 300 known materials: templates alone 61.7%, templates + CrystaLLM 69.3%, Steps 48 and 61), so the K-Ont + CrystaLLM + CHGNet architecture stands there; for
new multi-metal Li oxides the proposals come from K-Ont and CHGNet picks.

## Step 72 — Retriever fine-tuned on relaxed energies (2026-11-12)

`abox/gen30k_ft.py`. The P2/P3 retriever (`kont_fw_minimal_plain`) fine-tuned on the Step 69 table: per formula, the
model's softmax over the candidates against softmax(−gap / 20 meV), gap = relaxed energy above the formula's best
candidate. 700 formulas (400 template + 300 mixed, 4,535 candidates), 5 epochs, lr 2e-5, 5-fold cross-validation
split by formula (every score comes from a model that never saw that formula); 7.5 min per init on the laptop GPU.
Same fine-tune from the plain OnT encoder (`OnT-MiniLM-L12-galen`) as the control. Test fixed before the run: the
fine-tuned ranker replaces the as-built one if its first pick has a higher stable share on templates, interval clear
of zero. Stable = relaxed E_hull ≤ 0.1 eV/atom.

| First pick by | Templates (400): stable | best of top 3 | Mixed (300): stable | best of top 3 |
|---|---|---|---|---|
| K-Ont retriever as built | 51.7% | 62.7% | 83.3% | 88.3% |
| Fine-tuned on energies, from the K-Ont retriever | 55.5% | 66.5% | 86.3% | 88.7% |
| Fine-tuned on energies, from plain OnT | **60.8%** | 67.2% | 86.3% | 88.7% |
| (Step 70) CHGNet single-point energy | 63.2% | 68.0% | 84.7% | 88.3% |
| (Step 70) boosted trees on K-Ont score, E_hull, stretch, size | 56.8% | 67.0% | 87.3% | 88.7% |

Against the as-built pick, lower relaxed energy (wins − losses) and stable share:
- From the K-Ont retriever: templates +11.0 [4.2, 17.8], stable +3.8 [0.0, 7.5]; mixed +18.7 [13.0, 24.7], stable +3.0 [0.7, 5.7].
- From plain OnT: templates +15.8 [9.2, 22.5], stable **+9.0 [5.5, 12.8]**; mixed +15.7 [10.0, 21.7], stable +3.0 [0.3, 5.7].
- K-Ont init vs plain init: templates −7.5 [−12.8, −2.5], stable −5.2 [−7.8, −2.8]; mixed +2.0 [−1.7, 6.0], stable 0.0.

**Reading.** Energy supervision improves the ranker: its picks are lower in energy in both sources, with intervals
clear of zero. On the fixed test (template stable share) the fine-tune from the K-Ont retriever misses narrowly
(+3.8, interval touching zero); the same fine-tune from the plain OnT encoder passes (+9.0) and is better than the
K-Ont start on templates. So for this task the gain comes from the energy labels, not from K-Ont's earlier
training; the retriever's framework fine-tune (same space group as a similar known compound) seems to be a prior
that 5 epochs on 560 formulas do not undo. One CHGNet single-point per candidate (63.2%) is still at least as good
as any learned ranker on templates and needs no training, and after relaxing three candidates all rankers land at
66–68% (templates) and 88–89% (mixed).
Caveats: one seed; 700 formulas; labels and test are both CHGNet; candidates are the Step 69 pool (K-Ont's top 4
plus 4 others), not the full candidate list.

**Where the method stands after Steps 69–72** (stable share, CHGNet, same formulas):
templates: random 43 → K-Ont pick 52 → energy-trained ranker 56–61 → K-Ont proposes + CHGNet single-point 63 →
top 3 relaxed 63–68 (pool ceiling 69.5); CrystaLLM-large alone 22. Mixed-site: random 75–79 → K-Ont 83 →
energy-trained 86 → top 3 relaxed 88–89 (ceiling 89).
Not done: applying the selection to the 26,193-CIF release (planned Step 73), more candidates per formula to lift
the ceiling, DFT confirmation.

## Step 73 — K-Ont vs OnT on two public RDF benchmarks: MUTAG and AIFB (2026-11-13)

Asked for by the guide: a comparison on datasets other than GALEN and PE malware. `bench/kont_rdf.py` (stages prep /
ont / folds / eval), the heart protocol (Step 52-heart, `heart/kont_heart.py`) on two graphs we did not build. Data:
the R-GCN benchmark copies (github.com/tkipf/relational-gcn; Ristoski et al. 2016), label relation already stripped;
`mutag_stripped.nt.gz` 577 KB, `aifb_stripped.nt.gz` 568 KB, six .tsv label files, in gitignored-by-rule `data/mutag`,
`data/aifb` (never commit). TBox for OnT built from each graph's own class hierarchy with OnT's `tbox.prepare`
(needs `JAVA_HOME` = Temurin 25 under AppData/Local/Programs/Eclipse Adoptium).

- **MUTAG**: 340 compounds, 74,227 triples, 142 classes, 138 subclass axioms; label mutagenic (129) or not (211).
  Sentence per compound: atom types and counts, bond types, ring / functional-group structures, charge range, lab test
  flags (none agrees with the label above chance: 36–62%).
- **AIFB**: 176 people, 29,043 triples, 54 classes, 47 named subclass axioms; label = research group (73 / 28 / 60 / 15).
  Every triple touching a research-group node dropped. Sentence: position, publication counts by type, years, topics,
  projects.
OnT: trained on the class hierarchy (20 epochs); an individual = mean OnT encoding of each group of its concept names,
concatenated. K-Ont: retrained inside each of 10 folds on that fold's training individuals (3 epochs, in-batch
negatives, ~3 min per fold). Embeddings → tangent space → PCA 16. Five classifiers, stratified 5-fold × 2, Wilcoxon.

| | MUTAG OnT | MUTAG K-Ont | AIFB OnT | AIFB K-Ont |
|---|---|---|---|---|
| Held-out individual typed under its class (top of all classes) | 39.4% | **100%** | 0.0% | **80.4%** |
| Distinct points for the individuals | 282 / 340 | 339 / 340 | 133 / 176 | 135 / 176 |
| Embedding alone, ROC-AUC: LogReg | 0.707 | 0.694 | 0.908 | 0.929 |
| Random forest | **0.777** | 0.708 | 0.901 | **0.928** |
| SVM | **0.759** | 0.715 | 0.911 | 0.934 |
| Gradient boosting | 0.760 | 0.687 | 0.889 | **0.914** |
| MLP | 0.636 | 0.627 | 0.757 | **0.839** |

K-Ont − OnT, embedding alone (AUC): **MUTAG −0.009 to −0.073** (significant for random forest p 0.014 and SVM p 0.049;
OnT better); **AIFB +0.021 to +0.082** (p < 0.05 for LogReg, random forest, gradient boosting, MLP; SVM p 0.11).
K-Ont − untrained encoder on the same sentence: MUTAG −0.008 to −0.048 (LogReg, SVM significant); AIFB −0.006 to
+0.071, none significant. Raw table + K-Ont vs raw table: MUTAG no gain except the MLP (+0.052, p 0.049); AIFB
+0.011 to +0.078, significant for SVM, gradient boosting, MLP. Raw table alone: MUTAG AUC 0.72–0.86, AIFB 0.79–0.94.

**Reading.** On both graphs K-Ont does what OnT cannot: it places unseen individuals under their class (100% and 80%
against 39% and 0%). As a feature vector for a classifier the result is mixed: better than OnT on AIFB, worse than
OnT on MUTAG, and on neither better than an untrained encoder reading the same sentence. This matches heart and PE
malware: K-Ont's training organises individuals in the ontology's geometry (typing, relations), but that training does
not by itself add label information; where the individuals are described by counts of many concept types (MUTAG:
atom and bond types), the mean of OnT's concept vectors is the better descriptor. One seed, small datasets.

## Step 74 — Preliminary comparison with OS-conditioned MatterGen on the same 31 Li-oxide systems (2026-11-12)

`bench/compare_mattergen.py`; MatterGen numbers from the team's draft (main_v2.pdf; summary statistics only). K-Ont: 1,240
release structures, 40 per system at random (seed 0), CHGNet relaxation (fmax 0.1, ≤ 300 steps), E above **MatterGen's
own reference hull** (Alex-MP-20, MP2020 correction; `bench/mattergen_reference.py`, 3,398 Li-Al-Fe-Mn-Ni-V-O entries,
downloaded 873 MB, sha256 verified; corrected energies equal our MP entries, median difference 0.0). Novelty against the
same reference with StructureMatcher; oxidation states with BVAnalyzer, as in the draft. Remaining difference: CHGNet
(ours) vs MatterSim (theirs). 1,239 of 1,240 relaxed.

| Metric | K-Ont (1,239) | MatterGen (15,980) |
|---|---|---|
| E_hull median (eV/atom) | **0.089** [0.087, 0.093] | 0.129 |
| E_hull ≤ 0.1 | **59.3%** [56.6, 62.0] | 28.4% [27.7, 29.1] |
| E_hull ≤ 0.05 | **11.8%** [10.1, 13.7] | 4.2% |
| ≤ 0.1 by elements 3 / 4 / 5 / 6 / 7 | 63 / 73 / 58 / 38 / 25% | 45 / 36 / 27 / 13 / 3% |
| Novel among stable | 94.1% | 92.4% |
| Stable and novel per structure | 55.9% | 18.8% (also requires the target OS) |
| BVS single / mixed / not assignable | 42.3 / 53.4 / 4.4% | 63.0 / 16.3 / 20.7% (unconditioned pool) |

MP-only hull instead: median 0.084, 66.5% ≤ 0.1 (the Alexandria phases raise E_hull by 5.5 meV/atom on average).
By source: host-based 62.3% ≤ 0.1, one-to-one 46.4%, host substitution 80.0%. Relaxation: median drop 42 meV/atom,
|ΔV| 3.9%. Six of MatterGen's ten ranked formulas are in the K-Ont release; K-Ont's best CHGNet E_hull for them is
0.043–0.103 (5 of 6 ≤ 0.1); theirs are DFT values (−0.005 to 0.023), not comparable.

**Reading.** On the same systems, hull and novelty reference, the K-Ont structures are about twice as often within
0.1 eV/atom, in every element count. Two limits: (1) the median gap, 40 meV/atom, is of the order of known differences
between universal force fields, so CHGNet vs MatterSim could account for part of it; DFT on a random subset of each
pipeline decides. (2) By the draft's oxidation-state criterion K-Ont is weaker: 53% of its structures are mixed valence,
because its formulas were built allowing mixed valence (e.g. Mn³⁺/Mn⁴⁺).

## Step 77 — Framework coverage funnel and a flag for "framework not in the pool" (2026-11-13)

No new training; counted from existing files (`data/crystallm/kg_pool.json`, `kg_ext_scores.json`,
`kg_ext_candidates.json`, `data/gen30k/release/manifest.csv`). Script: `bench/coverage_flag.py`.

| Held-out materials (K-Ont-unseen, usable CIF) | n | share |
|---|---|---|
| all | 952 | 100% |
| same anonymous formula exists in the pool | 902 | 94.7% (50 have no candidate) |
| some candidate has the true space group (coverage) | 772 | 85.6% of 902 (90.9% with the extended pool) |
| true structure within K-Ont's first 8 / first pick | 644 / 546 | 71.4% / 60.5% of 902 |

Uncovered (130 of 902) vs covered (772): median K-Ont top-1 score 0.55 vs 0.62 (AUC 0.71), median number of
candidates 13.5 vs 58 (AUC 0.73). The lowest-scoring 10% of targets is 51% uncovered (base rate 14.4%), lowest 20%
34%. A usable low-confidence flag, not a detector; not yet applied to the release.

Release set: 10,675 formulas, 1,089 frameworks; the 100 most used frameworks give 78.9% of structures; one-to-one
templates exist for 321/344 ternary, 1,206/3,561 quaternary, 604/4,370 quinary, 0 senary/septenary formulas (the
rest are host-based only); 14,369 of 26,193 structures are P1 after metal ordering (103 space groups).

Figure labels in `abox/hyperbolic_plots.py` changed to "Before: OnT, not trained on the battery graph" /
"After: K-Ont, trained on the battery graph" (the old "never saw the battery graph" read as if no individuals were
shown; OnT encodes our sentences, it was just never trained on them). Panel deck: slides 5.2-5.6 added.

## Step 78 — MatterSim S.U.N. screen of both generators; integrated K-Ont -> MatterGen architecture (2026-11-14)

Team HPC run (`sun_summary.py`, MatterSim relaxation, S = E_hull <= 0.1 eV/atom) on the full K-Ont release and the team's
OS-conditioned MatterGen set for the same 31 systems. Per-system tables transcribed into `bench/mattersim_sun_compare.py`
(sums checked against the printed totals) -> `data/gen30k/mattersim_sun/summary.json`, `docs/diagrams/report/F5_mattersim_sun.png`.

| Same 31 systems, MatterSim, same script | K-Ont (26,193) | MatterGen (31,744) |
|---|---|---|
| on target (Li, O, every system element) | 100% | 58.7% |
| stable / novel | 56.3% / 98.0% | 46.8% / 82.2% |
| unique among stable & novel | 98.2% | 38.8% |
| S.U.N. | **53.5%** (14,013) | 11.9% (3,780) |
| at or below hull (E_hull <= 0); S.U.N. at/below | 11 (4.2 per 10k); 10 | **204 (64.3 per 10k); 145** |
| S.U.N. by elements 3/4/5/6/7 | 37/65/54/38/25% | 16/14/10/8/9% |

K-Ont by source: host-based 58.5% S.U.N., one-to-one 31.3%, host substitution 26.5%; formulas already in MP 38.2%,
new 54.2%. 17 of the 20 distinct compositions among MatterGen's 29 DFT-stable candidates (incl. synthesised
Li3Mn2NiO6) are in the K-Ont formula set (missing: Li4Mn3O5, Li2Mn2Ni5O9, Li3Mn2Ni3O7).

Reading: by the criteria in use (MLFF/S.U.N. E_hull <= 0.1, DFT <= 0.03 eV/atom) K-Ont leads on every measure; the
E_hull <= 0 columns are not a selection criterion and are not used. Templates are bound to 1,089 known frameworks;
MatterGen is not, which is the case for integration. Integrated architecture for the external review (`docs/diagrams/make_integrated_diagrams.py`):
K-Ont S.U.N. formulas + bond-valence oxidation states become MatterGen CSP conditions; single-valence K-Ont S.U.N.
structures extend the OS-adapter training set (MP Li-TM-O); both streams share MatterSim -> S.U.N. -> DFT. Status:
both integration runs not yet done.

## Step 80 — Experiment A: OnT's own benchmark extended to individuals, 5 datasets x 3 arms x 3 seeds (2026-11-26)

Code in `expA/` (build, train, evaluate, galen, report, queue; design in `expA/README.md`); data and results in
gitignored `data/expA/` (`report.md`, `summary.json`). Question: on OnT's own ranking tasks and score, applied to
individuals, does K-Ont beat OnT as published and OnT with the ABox converted the way OnT's paper points to (Box2EL
rewrite, `{a}` named by its label, rows written by OnT's own `prepare_ontology_data` rules)?

Protocol. All arms start from `Hui97/OnT-MiniLM-L12-galen`, batch 32, 15% TBox replay, identical optimiser steps
(one pass over steps x 32 tiled rows, so OnT's epoch-scaled warm-up is identical; steps = K-Ont's max(2 epochs, 600)),
seeds 0-2. Descriptions never contain a test target (type and target-relation lines removed); training facts pointing
to non-training individuals dropped; lambda tuned per model and input on validation individuals; the T2 scorer
(rotation vs "r some B" text) chosen per model on validation; every model scored with names and with descriptions.
Ranks filtered. Paired bootstrap (2,000) on per-query reciprocal rank averaged over seeds. 45 trainings, 23:46-04:06,
none failed; evaluation 12 min; GALEN 4.4 h.

MRR (3 seeds; main table: released OnT and TBox-trained OnT fed descriptions, rewrite fed names, K-Ont fed descriptions):

| Dataset / task / setting (n) | OnT released | OnT TBox-trained | OnT + Box2EL rewrite | **K-Ont** | K-Ont − rewrite [95%] |
|---|---|---|---|---|---|
| DBpedia type prediction, unseen individuals (3,000) | 0.610 | 0.255 | 0.333 | **0.927** | +0.594 [+0.579, +0.610] |
| DBpedia type prediction, unseen classes (440) | 0.578 | 0.178 | 0.341 | **0.768** | +0.427 [+0.383, +0.468] |
| DBpedia type inference, seen (3,000) | 0.355 | **0.714** | 0.256 | 0.397 | +0.141; vs TBox-trained −0.317 |
| DBpedia type inference, unseen (3,000) | 0.363 | **0.722** | 0.258 | 0.404 | +0.145; vs TBox-trained −0.318 |
| WordNet type prediction, seen (315) | 0.191 | 0.260 | 0.132 | **0.509** | +0.377 [+0.319, +0.433] |
| WordNet type prediction, unseen (1,365) | 0.280 | 0.355 | 0.203 | **0.556** | +0.353 [+0.324, +0.381] |
| WordNet part-of prediction, seen (578) | 0.339 | 0.342 | 0.265 | **0.557** | +0.292 [+0.255, +0.330] |
| WordNet part-of prediction, unseen (594) | 0.393 | 0.399 | 0.262 | **0.633** | +0.371 [+0.331, +0.409] |
| WordNet type inference, seen / unseen (3,000 each) | 0.012 / 0.012 | 0.029 / 0.027 | 0.020 / 0.019 | **0.040 / 0.041** | +0.020 / +0.022 (all near zero, 74k classes) |
| AIFB type prediction, seen (9) | 0.020 | 0.020 | **0.856** | 0.844 | −0.012 [−0.074, +0.056] |
| AIFB type prediction, unseen (53) | 0.222 | 0.612 | 0.893 | **0.953** | +0.060 [+0.010, +0.114] |
| AIFB relation prediction, seen (242) | 0.187 | 0.168 | 0.148 | **0.256** | +0.108 [+0.066, +0.151] |
| AIFB relation prediction, unseen (462) | 0.239 | 0.202 | 0.154 | **0.254** | +0.100; vs released +0.015 [−0.014, +0.046] |
| AIFB type inference, seen (110) | 0.102 | 0.421 | **0.528** | 0.515 | −0.012 [−0.050, +0.026] |
| AIFB type inference, unseen (64) | 0.113 | 0.415 | **0.610** | 0.580 | −0.031 [−0.095, +0.031] |
| MUTAG has-structure, seen (241) | 0.204 | 0.219 | **0.346** | 0.330 | −0.016 [−0.044, +0.011] |
| MUTAG has-structure, unseen (567) | 0.249 | 0.275 | **0.355** | 0.329 | −0.026 [−0.046, −0.008] |
| Battery relations, seen (1,028) | 0.306 | 0.274 | 0.937 | **0.953** | +0.016 [+0.007, +0.024] |
| Battery relations, unseen (1,480) | 0.315 | 0.271 | 0.933 | **0.951** | +0.017 [+0.011, +0.024] |

(T1 is skipped where a dataset has fewer than 3 direct types: MUTAG, battery.) Input check: the rewrite fed
descriptions does worse than fed names nearly everywhere (e.g. battery 0.30 vs 0.94), and K-Ont fed names loses most
of its advantage (DBpedia 0.30, WordNet 0.04-0.25), except AIFB type inference, where K-Ont with names is best (0.64 /
0.69): the description is what carries K-Ont's gain.

GALEN (OnT's evaluator, seed-0 model per arm and dataset, "sentence_combined"): prediction MRR released 0.339; trained
models 0.321-0.346 (K-Ont 0.321-0.335, rewrite 0.325-0.346, TBox-trained 0.327-0.342). Inference MRR released 0.022
(= Step 49); K-Ont 0.008-0.027, rewrite 0.018-0.023, TBox-trained 0.011-0.028. Low inference numbers are OnT's protocol,
not a bug: the evaluator is unfiltered and the query concept is among its own candidates, so nf1 H@1 is 0 for every
model.

Reading. K-Ont wins wherever the individual's text carries the signal (DBpedia, WordNet: +0.29 to +0.59 MRR over the
rewrite, +0.2 to +0.3 over released OnT, including classes with no training individuals), matches the rewrite where
names already identify the target (AIFB, MUTAG seen, battery; slightly ahead on battery, slightly behind on MUTAG
unseen), and keeps GALEN prediction like the other arms. Weak point: DBpedia type inference, where OnT trained on the
TBox only is far ahead (0.71 vs 0.40) — training on direct types pulls the individual toward its leaf class.

Follow-up (same day, `expA/followup_anc.sh`, arm `kanc`): K-Ont + one training row per entailed ancestor class of each
training individual (the reasoner's closure, random non-true negative), same 1,657-step budget, 3 seeds, DBpedia only.

| DBpedia (MRR, 3 seeds) | OnT TBox-trained | K-Ont | K-Ont + ancestor rows | +ancestors − TBox-trained [95%] |
|---|---|---|---|---|
| type inference, unseen individuals | 0.722 | 0.404 | **0.737** | +0.015 [+0.000, +0.030] |
| type prediction, unseen individuals | 0.255 | **0.927** | 0.906 | +0.651 |
| type prediction, unseen classes | 0.178 | **0.768** | 0.702 | +0.524 |
| GALEN prediction / inference MRR (seed 0) | 0.327 / 0.017 | 0.321 / 0.016 | 0.308 / 0.018 | |

(Type inference on seen individuals, 0.737, is not inference for this arm: those classes are stated in training.)
The gap was the training rows, not the encoder: with the closure K-Ont matches or edges OnT on ancestors (H@10 100%)
and keeps a +0.65 lead on direct types, at a cost of −0.02 on direct types, −0.07 on unseen classes and −0.013 on
GALEN prediction. Recommended K-Ont recipe: include closure rows when ancestor recall matters.

Follow-up part 2 (`expA/followup_anc_all.sh`, 11:50-14:50): `kanc` on the other four datasets, 3 seeds, same budgets.
MUTAG and battery have no ancestor above any direct type, so `kanc` = `kont` there (identical rows and models). On
WordNet the closure is 70,798 distinct rows (vs 15,313) in the same 958 steps, so each row is seen < 0.5 times.

| MRR, 3 seeds | best baseline | K-Ont | K-Ont + ancestors | + ancestors − best baseline [95%] | − K-Ont |
|---|---|---|---|---|---|
| WordNet type, seen / unseen | 0.260 / 0.355 | 0.509 / 0.556 | 0.374 / 0.503 | +0.114 / +0.148 | −0.135 / −0.053 |
| WordNet part-of, seen / unseen | 0.342 / 0.399 | 0.557 / 0.633 | 0.557 / 0.623 | +0.215 / +0.224 | 0.000 / −0.010 |
| WordNet type inference, unseen | 0.027 | 0.041 | 0.092 | +0.064 | +0.050 |
| AIFB type, seen (n = 9) / unseen | 0.856 / 0.893 (rewrite) | 0.844 / 0.953 | 0.691 ± 0.179 / 0.893 | −0.166 [−0.250, −0.073] / 0.000 | −0.153 / −0.060 |
| AIFB relation, seen / unseen | 0.187 / 0.239 | 0.256 / 0.254 | 0.256 / 0.251 | +0.068 / +0.013 (n.s.) | 0 |
| AIFB type inference, unseen | 0.610 (rewrite) | 0.580 | **0.882** | +0.272 [+0.203, +0.345] | +0.302 |
| GALEN prediction / inference (seed 0) | 0.339 / 0.022 (released) | 0.321-0.335 / 0.008-0.027 | 0.308-0.335 / 0.008-0.030 | | |

Test sets only (seen-individual inference excluded for `kanc`, it is trained on those classes), 17 sets, vs the
strongest baseline per set: K-Ont 11 wins / 4 ties / 2 losses (DBpedia inference −0.32, MUTAG unseen −0.026);
K-Ont + ancestors 12 / 3 / 2 (AIFB seen typing −0.17 on 9 queries with seed sd 0.18, MUTAG unseen −0.026).
Decision: final recipe = K-Ont + ancestor (closure) rows. It removes the only large loss and wins inference on
every dataset (DBpedia 0.74, AIFB 0.88, WordNet 0.09), at a cost on direct types (WordNet −0.05 to −0.14, DBpedia
unseen classes −0.07, AIFB −0.06 to −0.15) that leaves it above every baseline except AIFB seen typing. Plain K-Ont
is reported as the ablation. Slides: `deliverables/G025_KOnt_ExperimentA.pptx` (8).
