"""Check the analytic DFT forces against central finite differences of the energy.

For one geometry and one state, compares forces from mlipft.dft_label.forces_eV_per_A with
F = -(E(x + h) - E(x - h)) / 2h on `--n-coords` coordinates picked at random (seeded),
using the same functional, basis, density fitting and D3(BJ). Also reports the sum of the
analytic forces, which should be ~0 (translation invariance; the DFT grid makes it
slightly non-zero). Each coordinate costs two SCFs, so run it on a small molecule.

Usage (repo root):
    python scripts/fd_gradient_check.py --split train --order 0 --state triplet --threads 4

Pass criterion (DECISIONS_LOG row 11): max |analytic - FD| < 5 meV/A on every checked
coordinate and a net force < 5 meV/A, in every state. With the grid response included,
train_102 g7 (singlet, PySCF 2.15.1) gave 0.03 meV/A and a net force of 0.0004 meV/A.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ase.io import read  # noqa: E402

from mlipft.dft_label import (  # noqa: E402
    HARTREE_TO_EV, STATES, build_molecule, converge, forces_eV_per_A, make_scf, open_shell_guess,
)

TOL_MEV_A = 5.0


def energy(symbols, coords, state, singlet_mo):
    charge, mult = STATES[state]
    mol = build_molecule(symbols, coords, charge, mult)
    dm0 = open_shell_guess(singlet_mo, mol.nelectron, mult) if mol.spin else None
    mf, _ = converge(make_scf(mol, conv_tol=1e-11), dm0)
    return mf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selection", type=Path, default=Path("data/selection"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--order", type=int, default=None, help="default: smallest geometry of the split")
    ap.add_argument("--states", nargs="+", default=list(STATES), choices=list(STATES))
    ap.add_argument("--n-coords", type=int, default=6)
    ap.add_argument("--h", type=float, default=1e-3, help="displacement in Angstrom")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("data/dft/fd_check.json"))
    args = ap.parse_args()
    from pyscf import lib
    if args.threads:
        lib.num_threads(args.threads)

    frames = read(args.selection / f"{args.split}.extxyz", index=":")
    at = min(frames, key=len) if args.order is None else next(f for f in frames if int(f.info["order"]) == args.order)
    symbols, x0 = at.get_chemical_symbols(), at.positions.copy()
    rng = np.random.default_rng(0)
    coords = [(int(i // 3), int(i % 3)) for i in rng.choice(3 * len(at), args.n_coords, replace=False)]
    print(f"{at.info['mol_id']} g{at.info['geom_id']}: {len(at)} atoms; coordinates {coords}", flush=True)

    singlet_mo = np.asarray(energy(symbols, x0, "singlet", None).mo_coeff)
    report = {"mol_id": str(at.info["mol_id"]), "geom_id": int(at.info["geom_id"]), "h_A": args.h,
              "tolerance_meV_per_A": TOL_MEV_A, "states": {}}
    for state in args.states:
        f_an = forces_eV_per_A(energy(symbols, x0, state, singlet_mo))
        rows = []
        for a, k in coords:
            xp, xm = x0.copy(), x0.copy()
            xp[a, k] += args.h
            xm[a, k] -= args.h
            ep = energy(symbols, xp, state, singlet_mo).e_tot
            em = energy(symbols, xm, state, singlet_mo).e_tot
            f_fd = -(ep - em) * HARTREE_TO_EV / (2 * args.h)
            rows.append({"atom": a, "xyz": k, "analytic": float(f_an[a, k]), "fd": float(f_fd),
                         "diff_meV_per_A": 1000 * abs(float(f_an[a, k]) - f_fd)})
        worst = max(r["diff_meV_per_A"] for r in rows)
        net = 1000 * float(np.abs(f_an.sum(axis=0)).max())
        report["states"][state] = {"rows": rows, "max_diff_meV_per_A": worst, "net_force_meV_per_A": net,
                                   "pass": bool(worst < TOL_MEV_A and net < TOL_MEV_A)}
        print(f"{state:8s} max |analytic - FD| {worst:.2f} meV/A, net force {net:.2f} meV/A, "
              f"{'PASS' if worst < TOL_MEV_A and net < TOL_MEV_A else 'FAIL'}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
