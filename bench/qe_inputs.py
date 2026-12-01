"""Step 75b: Quantum ESPRESSO inputs for the K-Ont DFT set, with the settings of the MatterGen draft (Table 2), so that
both pipelines are judged by the same DFT evaluator.

    PBE+U (Hubbard, atomic projectors)   U: Mn 3.9, Fe 5.3, Ni 6.2, V 3.2 eV (Materials Project values)
    GBRV ultrasoft pseudopotentials      ecutwfc 45 Ry, ecutrho 360 Ry
    Marzari-Vanderbilt smearing 0.02 Ry  k-point spacing 0.15 1/A
    collinear spin, ferromagnetic high-spin start following the BVS oxidation states
    vc-relax, BFGS                       etot_conv_thr 1e-5 Ry, forc_conv_thr 1e-4 Ry/bohr, conv_thr 1e-6 Ry

Per structure: <id>/pw.in. Plus run_array.slurm (one job per structure) and manifest.csv.
Each transition metal is split into one QE species per oxidation state (e.g. Mn1 = Mn2+, Mn2 = Mn4+) so its starting
moment can follow that state; U is applied to every such species.

To confirm with the teammate before submitting (their exact choices are not in the draft):
  * pseudopotential file names (edit PSEUDO below or pass --pseudo-dir to read z_valence from the UPF files)
  * k-point convention: here n_i = ceil(|b_i| / 0.15) with |b_i| including 2*pi (ASE / pymatgen convention)
  * the 7 fitted energy shifts (Delta mu) used to place QE energies on the MP2020 hull: reuse theirs unchanged

    .venv-crystallm/Scripts/python.exe bench/qe_inputs.py [--set data/gen30k/screen/dft_set.csv] [--pseudo-dir <dir>]
"""
import argparse
import csv
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "gen30k", "dft_paramrudra")
U = {"Mn": 3.9, "Fe": 5.3, "Ni": 6.2, "V": 3.2}
PSEUDO = {"Li": "li_pbe_v1.4.uspp.F.UPF", "O": "o_pbe_v1.2.uspp.F.UPF", "Al": "al_pbe_v1.uspp.F.UPF", "Mn": "mn_pbe_v1.5.uspp.F.UPF",
          "Fe": "fe_pbe_v1.5.uspp.F.UPF", "Ni": "ni_pbe_v1.4.uspp.F.UPF", "V": "v_pbe_v1.4.uspp.F.UPF"}
ZVAL = {"Li": 3, "O": 6, "Al": 3, "Mn": 15, "Fe": 16, "Ni": 18, "V": 13}   # GBRV; overridden from UPF if --pseudo-dir
MASS = {"Li": 6.941, "O": 15.999, "Al": 26.982, "Mn": 54.938, "Fe": 55.845, "Ni": 58.693, "V": 50.942}
# high-spin d-electron count -> unpaired electrons (Bohr magnetons)
D_ELEC = {"Mn": 7, "Fe": 8, "Ni": 10, "V": 5}


def high_spin(el, ox):
    d = D_ELEC[el] - ox
    return d if d <= 5 else 10 - d


def zval_from_upf(path):
    t = open(path, encoding="utf-8", errors="ignore").read(20000)
    m = re.search(r'z_valence\s*=\s*"\s*([0-9.Ee+-]+)', t) or re.search(r"([0-9.]+)\s+Z valence", t)
    return float(m.group(1)) if m else None


def kgrid(lattice, spacing):
    return [max(1, math.ceil(lattice.reciprocal_lattice.abc[i] / spacing)) for i in range(3)]


def write_input(s, states, name, kspacing, zval):
    """states: per-site oxidation state list (BVS on the relaxed structure)"""
    species, labels = {}, []
    for site, q in zip(s, states):
        el = site.specie.symbol
        key = (el, int(q)) if el in U else (el, None)
        if key not in species:
            n = sum(1 for k in species if k[0] == el) + 1
            species[key] = el if el not in U else f"{el}{n}"
        labels.append(species[key])
    nsp = len(species)
    L = []
    L += ["&CONTROL", "  calculation = 'vc-relax'", f"  prefix = '{name}'", "  outdir = './tmp'", "  pseudo_dir = './pseudo'",
          "  etot_conv_thr = 1.0d-5", "  forc_conv_thr = 1.0d-4", "  nstep = 300", "  tprnfor = .true.", "  tstress = .true.", "/",
          "&SYSTEM", "  ibrav = 0", f"  nat = {len(s)}", f"  ntyp = {nsp}", "  ecutwfc = 45", "  ecutrho = 360",
          "  occupations = 'smearing'", "  smearing = 'mv'", "  degauss = 0.02", "  nspin = 2"]
    for i, ((el, q), lab) in enumerate(species.items(), 1):
        mom = high_spin(el, q) if q is not None else 0
        L.append(f"  starting_magnetization({i}) = {min(1.0, mom / zval[el]) if mom else 0.0:.4f}")
    L += ["/", "&ELECTRONS", "  conv_thr = 1.0d-6", "  mixing_beta = 0.3", "  electron_maxstep = 200", "/",
          "&IONS", "  ion_dynamics = 'bfgs'", "/", "&CELL", "  cell_dynamics = 'bfgs'", "  press_conv_thr = 0.5", "/",
          "ATOMIC_SPECIES"]
    for (el, q), lab in species.items():
        L.append(f"  {lab:4s} {MASS[el]:8.3f}  {PSEUDO[el]}")
    L.append("CELL_PARAMETERS angstrom")
    for v in s.lattice.matrix:
        L.append("  " + "  ".join(f"{x:14.8f}" for x in v))
    L.append("ATOMIC_POSITIONS crystal")
    for lab, site in zip(labels, s):
        L.append(f"  {lab:4s} " + "  ".join(f"{x:12.8f}" for x in site.frac_coords))
    k = kgrid(s.lattice, kspacing)
    L += ["K_POINTS automatic", f"  {k[0]} {k[1]} {k[2]} 0 0 0", "HUBBARD (atomic)"]
    for (el, q), lab in species.items():
        if el in U:
            L.append(f"  U {lab}-3d {U[el]}")
    return "\n".join(L) + "\n", species, k


SLURM = """#!/bin/bash
#SBATCH --job-name=kont_dft
#SBATCH --array=1-{n}%{par}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={cores}
#SBATCH --time={walltime}
#SBATCH --partition={partition}
#SBATCH --output=logs/%x_%A_%a.out
# Param Rudra: set the partition, account and module names for your allocation before submitting.
module purge
module load {qe_module}
ID=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" manifest.csv | cut -d, -f1)
cd "$ID"
ln -sfn ../pseudo pseudo
[ -f pw.out ] && grep -q "JOB DONE" pw.out && exit 0
srun pw.x -nk {npool} -in pw.in > pw.out
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=os.path.join(HERE, "data", "gen30k", "screen", "dft_set.csv"))
    ap.add_argument("--relaxed", default=os.path.join(HERE, "data", "gen30k", "screen", "relaxed.json"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--kspacing", type=float, default=0.15)
    ap.add_argument("--pseudo-dir", default=None)
    ap.add_argument("--cores", type=int, default=48)
    ap.add_argument("--par", type=int, default=20, help="array jobs running at once")
    ap.add_argument("--walltime", default="24:00:00")
    ap.add_argument("--partition", default="standard")
    ap.add_argument("--qe-module", default="quantum-espresso/7.2")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, "abox"))
    from pymatgen.analysis.bond_valence import BVAnalyzer
    from pymatgen.core import Structure
    zval = dict(ZVAL)
    if a.pseudo_dir:
        for el, f in PSEUDO.items():
            z = zval_from_upf(os.path.join(a.pseudo_dir, f)) if os.path.exists(os.path.join(a.pseudo_dir, f)) else None
            if z:
                zval[el] = z
    rows = list(csv.DictReader(open(a.set, encoding="utf-8")))
    R = json.load(open(a.relaxed))
    os.makedirs(a.out, exist_ok=True)
    man = []
    for r in rows:
        s = Structure.from_str(R[r["id"]]["cif"], fmt="cif")
        try:
            states = BVAnalyzer().get_valences(s)
        except Exception:
            continue
        d = os.path.join(a.out, r["id"])
        os.makedirs(d, exist_ok=True)
        txt, species, k = write_input(s, states, r["id"], a.kspacing, zval)
        open(os.path.join(d, "pw.in"), "w").write(txt)
        s.to(filename=os.path.join(d, "start.cif"))
        man.append([r["id"], r["formula"], len(s), "x".join(map(str, k)), " ".join(sorted(v for v in species.values())), r.get("dft_reason", ""), r["ehull_chgnet"]])
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "formula", "n_atoms", "kgrid", "species", "reason", "ehull_chgnet"])
        w.writerows(man)
    npool = 2
    open(os.path.join(a.out, "run_array.slurm"), "w", newline="\n").write(SLURM.format(n=len(man), par=a.par, cores=a.cores, walltime=a.walltime,
                                                                                         partition=a.partition, qe_module=a.qe_module, npool=npool))
    open(os.path.join(a.out, "README.txt"), "w").write(
        "K-Ont DFT set for Param Rudra (Step 75b).\n"
        "1. Copy this folder to the cluster. Put the GBRV UPF files named in each pw.in into ./pseudo/.\n"
        "2. Edit run_array.slurm: partition, account, QE module, cores per node.\n"
        "3. mkdir logs && sbatch run_array.slurm   (finished jobs are skipped on resubmission)\n"
        "4. Energies are placed on the MP2020 hull with the teammate's fitted shifts (Delta mu); reuse them unchanged.\n"
        "Settings follow the MatterGen draft, Table 2. Confirm pseudopotential files and k-point convention with the teammate.\n")
    print(f"wrote {len(man)} inputs to {a.out}")


if __name__ == "__main__":
    main()
