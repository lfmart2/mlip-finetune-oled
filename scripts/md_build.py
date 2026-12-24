"""Build one box and write it to a folder (env: md).

    python scripts/md_build.py --system toluene --n 100 --seed 1 --out runs/md/toluene_n100_s1
    python scripts/md_build.py --system toluene --n 1 --gas --out runs/md/toluene_gas
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlipft import md_systems as ms  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", choices=sorted(ms.SYSTEMS), required=True)
    ap.add_argument("--n", type=int, default=None, help="number of molecules")
    ap.add_argument("--seed", type=int, default=1, help="Packmol seed; one per independent box")
    ap.add_argument("--density", type=float, default=None, help="packing density in g/cm3")
    ap.add_argument("--gas", action="store_true", help="one molecule in vacuum, no cutoffs")
    ap.add_argument("--cutoff-nm", type=float, default=None,
                    help="non-default cutoff, ONLY for boxes used for MLIP timing")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec = ms.SYSTEMS[a.system]
    n = 1 if a.gas else (a.n or spec["n_default"])
    rho = a.density or spec["pack_density"]
    t0 = time.perf_counter()

    mol = ms.make_molecule(spec["smiles"])
    coords = mol.conformers[0].m_as("nanometer")
    coords = coords - coords.mean(axis=0)
    symbols = [at.symbol for at in mol.atoms]
    mass = sum(at.mass.m_as("dalton") for at in mol.atoms)
    if a.gas:
        edge, pos = None, np.asarray(coords)
    else:
        edge = ms.box_edge_nm(n, mass, rho)
        pos = ms.pack_box(symbols, coords, n, edge, a.seed)
    top, system = ms.parametrise(mol, n, pos, edge, cutoff_nm=a.cutoff_nm)
    meta = ms.write_system(a.out, top, system, pos, {
        "system": a.system, "smiles": spec["smiles"], "n_molecules": n,
        "atoms_per_molecule": mol.n_atoms, "molar_mass": round(mass, 4), "gas": a.gas,
        "edge_nm": edge, "pack_density": None if a.gas else rho, "seed": a.seed,
        "force_field": ms.FORCE_FIELD, "cutoff_nm": a.cutoff_nm or "force field (0.9)",
        "constraints": system.getNumConstraints(),
        "versions": {p: ms.package_version(p) for p in
                     ("openmm", "openff-toolkit", "openff-interchange", "openff-nagl",
                      "openff-nagl-models", "openff-forcefields", "packmol", "numpy")},
    })
    print(f"{a.system}: {n} molecules, {meta['n_atoms']} atoms, edge "
          f"{'none (gas)' if edge is None else f'{edge:.3f} nm'}, {system.getNumConstraints()} "
          f"constraints, {time.perf_counter() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
