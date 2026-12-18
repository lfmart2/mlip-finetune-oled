"""DFT energies and forces in three states for one geometry (PySCF), with stability checks.

Labels for the revised brief (DECISIONS_LOG rows 2-3): wB97X-D3(BJ)/def2-SVP, density
fitting (def2-universal-jkfit), at fixed geometries chosen by mlipft/selection.py.

    singlet   charge 0, multiplicity 1   RKS
    cation    charge 1, multiplicity 2   UKS, started from the singlet orbitals
    triplet   charge 0, multiplicity 3   UKS, started from the singlet orbitals

Order of work for one open-shell state: SCF (DIIS, then Newton if DIIS fails) -> internal
stability analysis if the policy asks for it (follow the instability and reconverge, at
most `max_rounds` times) -> analytic gradient of the final solution. So the forces always
belong to the solution that passed the check.

Stability policy (row 3): every triplet; a cation only if `cation_sampled` says so (a fixed
20% of geometries, chosen by a hash of mol_id and geom_id, so every machine agrees).

Adapted from lfmart2/mace-cs v1.0, dft_check/dft_single_points.py and stability_check.py.

Functions:
    build_molecule, make_scf     PySCF objects for one state
    open_shell_guess             UKS start density from the singlet orbitals
    cation_sampled               is this geometry in the 20% cation stability sample?
    converge                     SCF with Newton fallback
    follow_instabilities         stability loop
    forces_eV_per_A              analytic gradient -> forces in eV/A
    label_state                  all of the above for one state
    label_geometry               three states; a failure is recorded, never dropped
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

HARTREE_TO_EV = 27.211386245988   # CODATA 2018 (same as ASE)
BOHR_TO_A = 0.529177210903        # CODATA 2018
STATES = {"singlet": (0, 1), "cation": (1, 2), "triplet": (0, 3)}
METHOD = {"xc": "wb97x-d3bj", "basis": "def2-svp", "auxbasis": "def2-universal-jkfit",
          "conv_tol_Eh": 1e-9}
CATION_FRACTION = 0.2


class DFTFailure(RuntimeError):
    """A state could not be labelled (no convergence, or still unstable at the end)."""


def build_molecule(symbols, coords, charge: int, mult: int, basis: str = METHOD["basis"]):
    from pyscf import gto

    return gto.M(atom=[(s, tuple(c)) for s, c in zip(symbols, coords, strict=True)],
                 unit="Angstrom", charge=charge, spin=mult - 1, basis=basis, verbose=0)


def make_scf(mol, conv_tol: float = METHOD["conv_tol_Eh"]):
    """RKS for the closed shell, UKS otherwise; wB97X-D3(BJ) with density fitting.

    In PySCF "wb97x-d3bj" means the wB97X-V functional without VV10 plus D3(BJ) from the
    pyscf-dispersion package; the D3(BJ) energy appears in mf.scf_summary["dispersion"].
    """
    from pyscf import dft

    mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
    mf.xc = METHOD["xc"]
    mf.conv_tol = conv_tol
    return mf.density_fit(auxbasis=METHOD["auxbasis"])


def open_shell_guess(singlet_mo: np.ndarray, n_electrons: int, mult: int) -> np.ndarray:
    """Alpha and beta density matrices built from the singlet orbitals.

    The lowest n_alpha orbitals are filled with alpha electrons and the lowest n_beta with
    beta electrons. Cation: one fewer beta electron. Triplet: one beta electron moved to
    the alpha LUMO.
    """
    n_alpha = (n_electrons + mult - 1) // 2
    n_beta = n_electrons - n_alpha
    occ_a = np.zeros(singlet_mo.shape[1])
    occ_b = np.zeros(singlet_mo.shape[1])
    occ_a[:n_alpha] = 1.0
    occ_b[:n_beta] = 1.0
    return np.array([(singlet_mo * occ_a) @ singlet_mo.T, (singlet_mo * occ_b) @ singlet_mo.T])


def cation_sampled(mol_id: str, geom_id: int, fraction: float = CATION_FRACTION) -> bool:
    """True for a fixed ~20% of geometries. The first 8 hex digits of SHA-256("mol_id:geom_id")
    are read as a number in [0, 1); below `fraction` means sampled. Same answer everywhere."""
    h = hashlib.sha256(f"{mol_id}:{int(geom_id)}".encode()).hexdigest()
    return int(h[:8], 16) / 16**8 < fraction


def converge(mf, dm0=None, diis_cycles: int = 50, newton_cycles: int = 50):
    """Run the SCF. If DIIS has not converged after `diis_cycles`, continue with PySCF's
    second-order (Newton) solver from the last density. Returns (mf, used_newton).
    Raises DFTFailure if neither converges."""
    mf.max_cycle = diis_cycles
    mf.kernel(dm0)
    if mf.converged:
        return mf, False
    dm_last = mf.make_rdm1()
    mf = mf.newton()
    mf.max_cycle = newton_cycles
    mf.kernel(dm0=dm_last)
    if not mf.converged:
        raise DFTFailure("SCF not converged after DIIS and Newton")
    return mf, True


def follow_instabilities(mf, max_rounds: int = 3):
    """Internal stability analysis; while unstable, restart from the lower solution PySCF
    found and reconverge. Returns (mf, E_initial, rounds) where rounds lists True/False per
    analysis. Raises DFTFailure if the last analysis is still unstable."""
    e_initial = float(mf.e_tot)
    rounds = []
    for _ in range(max_rounds):
        mo_new, _, stable, _ = mf.stability(return_status=True)
        rounds.append(bool(stable))
        if stable:
            return mf, e_initial, rounds
        mf, _ = converge(mf, dm0=mf.make_rdm1(mo_new, mf.mo_occ))
    raise DFTFailure(f"still unstable after {max_rounds} rounds")


def forces_eV_per_A(mf) -> np.ndarray:
    """Forces = minus the analytic energy gradient, converted from Eh/Bohr to eV/A.

    grid_response=True adds the derivative of the DFT integration grid, which moves with
    the atoms. Without it the forces miss up to 6 meV/A on some atoms and do not sum to zero
    (9.5 meV/A net force on train_102 g7); with it they match finite differences to 0.03
    meV/A (DECISIONS_LOG row 11). The gradient includes D3(BJ)."""
    g = mf.nuc_grad_method()
    g.grid_response = True
    grad = g.kernel()
    return -np.asarray(grad) * HARTREE_TO_EV / BOHR_TO_A


def label_state(symbols, coords, state: str, singlet_mo=None, check_stability: bool = False,
                max_rounds: int = 3) -> dict:
    """SCF -> (stability loop) -> forces for one state; returns a record with timings."""
    charge, mult = STATES[state]
    mol = build_molecule(symbols, coords, charge, mult)
    dm0 = open_shell_guess(singlet_mo, mol.nelectron, mult) if mol.spin and singlet_mo is not None else None

    t0 = time.perf_counter()
    mf, used_newton = converge(make_scf(mol), dm0)
    t1 = time.perf_counter()
    e_initial, rounds = float(mf.e_tot), []
    if check_stability:
        mf, e_initial, rounds = follow_instabilities(mf, max_rounds)
    t2 = time.perf_counter()
    if used_newton or len(rounds) > 1:
        # gradient on a plain DF-SCF object at the final density (a Newton wrapper is
        # not used for gradients); it must reconverge to the same energy
        polished = make_scf(mol)
        polished.kernel(mf.make_rdm1())
        if not polished.converged or abs(polished.e_tot - mf.e_tot) > 1e-7:
            raise DFTFailure("final solution changed when re-converged for the gradient")
        mf = polished
    forces = forces_eV_per_A(mf)
    t3 = time.perf_counter()

    s2_exact = 0.5 * (mult - 1) * (0.5 * (mult - 1) + 1)
    s2 = 0.0 if mol.spin == 0 else float(mf.spin_square()[0])
    return {
        "state": state, "charge": charge, "multiplicity": mult,
        "energy_Eh": float(mf.e_tot), "energy_eV": float(mf.e_tot) * HARTREE_TO_EV,
        "dispersion_Eh": float(np.sum(mf.scf_summary.get("dispersion", 0.0))),
        "forces_eV_per_A": forces.tolist(),
        "newton_fallback": used_newton,
        "stability_checked": check_stability, "stability_rounds": rounds,
        "lowering_by_stability_meV": (e_initial - float(mf.e_tot)) * HARTREE_TO_EV * 1000,
        "s2": s2, "s2_exact": s2_exact, "n_ao": int(mol.nao_nr()),
        "wall_s": {"scf": round(t1 - t0, 1), "stability": round(t2 - t1, 1), "gradient": round(t3 - t2, 1)},
        "_mo_coeff": np.asarray(mf.mo_coeff) if mol.spin == 0 else None,
    }


def label_geometry(symbols, coords, mol_id: str, geom_id: int, max_rounds: int = 3) -> dict:
    """Singlet, cation and triplet for one geometry.

    Returns {"status": "ok", "states": {...}} or, if any state fails, {"status":
    "quarantined", "reason": ..., "states": {whatever finished}}. The caller writes both
    kinds to disk; a quarantined geometry is never dropped silently.
    """
    out = {"status": "ok", "states": {}}
    try:
        singlet = label_state(symbols, coords, "singlet")
        singlet_mo = singlet.pop("_mo_coeff")
        out["states"]["singlet"] = singlet
        for state in ("cation", "triplet"):
            check = state == "triplet" or cation_sampled(mol_id, geom_id)
            rec = label_state(symbols, coords, state, singlet_mo, check, max_rounds)
            rec.pop("_mo_coeff")
            out["states"][state] = rec
    except Exception as exc:  # recorded with its reason, see docstring
        out["status"] = "quarantined"
        out["reason"] = f"{type(exc).__name__}: {exc}"
        for rec in out["states"].values():
            rec.pop("_mo_coeff", None)
    return out
