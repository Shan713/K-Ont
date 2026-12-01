"""Step 76: MatterGen's own reference set (Alex-MP-20, MP2020-corrected energies) for the Li-Al-Fe-Mn-Ni-V-O space.

Source: github.com/microsoft/mattergen, data-release/alex-mp/reference_MP2020correction.gz (873 MB, gzip-compressed
LMDB; each value is a pickled ComputedStructureEntry.as_dict(), i.e. plain data). Read with a restricted unpickler that
refuses every class or function reference, so the file can only yield plain data.

  extract   keep every entry whose elements are a subset of {Li, Al, Fe, Mn, Ni, V, O}
            -> data/mattergen_ref/li_tm_o_entries.json.gz   (composition, energy, entry_id, structure dict)
  Use:  hull_fn_mg()  E above MatterGen's reference hull (same hull as the MatterGen draft)
        novel_mg(structure)  False if StructureMatcher matches an entry with the same reduced formula

    .venv-crystallm/Scripts/python.exe bench/mattergen_reference.py --stage extract
"""
import argparse
import gzip
import itertools
import json
import os
import pickle
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "data", "mattergen_ref")
SRC = os.path.join(D, "download", "reference_MP2020correction.gz")
OUT = os.path.join(D, "li_tm_o_entries.json.gz")
ELS = ["Al", "Fe", "Li", "Mn", "Ni", "O", "V"]


class _PlainOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def plain(b):
    import io
    return _PlainOnly(io.BytesIO(b)).load()


def stage_extract(a):
    import lmdb
    raw = os.path.join(D, "reference_MP2020correction.lmdb")
    if not os.path.exists(raw):
        with gzip.open(SRC, "rb") as fi, open(raw, "wb") as fo:
            shutil.copyfileobj(fi, fo, 64 << 20)
    env = lmdb.open(raw, subdir=False, readonly=True, lock=False, readahead=False, meminit=False, max_readers=1)
    out, n_sys = [], 0
    with env.begin() as txn:
        g = lambda k: (lambda v: plain(v) if v is not None else None)(txn.get(k.encode("ascii")))
        systems = set(g("chemical_systems"))
        print("chemical systems in the reference:", len(systems))
        for r in range(1, len(ELS) + 1):
            for comb in itertools.combinations(ELS, r):
                cs = "-".join(sorted(comb))
                if cs not in systems:
                    continue
                n_sys += 1
                for rf in g(f"{cs}.reduced_formulas"):
                    for i in range(g(f"{cs}.{rf}.length")):
                        e = g(f"{cs}.{rf}.{i}")
                        out.append({"entry_id": e.get("entry_id"), "composition": e["composition"], "energy": e["energy"],
                                    "correction": e.get("correction") or sum(float(x.get("value", 0.0)) for x in (e.get("energy_adjustments") or []) if isinstance(x, dict)),
                                    "data": {k: v for k, v in (e.get("data") or {}).items() if isinstance(v, (int, float, str))},
                                    "structure": e["structure"]})
    env.close()
    with gzip.open(OUT, "wt", encoding="utf-8") as fh:
        json.dump(out, fh)
    src = {}
    for e in out:
        k = str(e["entry_id"]).split("-")[0]
        src[k] = src.get(k, 0) + 1
    print(f"{len(out)} entries over {n_sys} sub-systems -> {OUT}; id prefixes {src}")
    if not a.keep_lmdb:
        os.remove(raw)


_cache = {}


def entries():
    if "e" not in _cache:
        with gzip.open(OUT, "rt", encoding="utf-8") as fh:
            _cache["e"] = json.load(fh)
    return _cache["e"]


def hull_fn_mg():
    """formula, energy per atom (MP-corrected scale) -> E above MatterGen's reference hull"""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition
    E = [PDEntry(Composition(e["composition"]), e["energy"] + (e["correction"] or 0.0)) for e in entries()]
    pds = {}

    def f(formula, e_atom):
        c = Composition(formula)
        cs = tuple(sorted(el.symbol for el in c.elements))
        if cs not in pds:
            pds[cs] = PhaseDiagram([x for x in E if {el.symbol for el in x.composition.elements} <= set(cs)])
        return float(pds[cs].get_e_above_hull(PDEntry(c, e_atom * c.num_atoms)))
    return f


def novel_mg():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Composition, Structure
    by = {}
    for e in entries():
        by.setdefault(Composition(e["composition"]).reduced_formula, []).append(e["structure"])
    sm = StructureMatcher()

    def f(s):
        refs = by.get(s.composition.reduced_formula, [])
        return not any(sm.fit(s, Structure.from_dict(r)) for r in refs), len(refs)
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["extract"])
    ap.add_argument("--keep-lmdb", action="store_true")
    a = ap.parse_args()
    stage_extract(a)
