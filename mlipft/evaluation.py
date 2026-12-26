"""Errors of one model against the DFT labels, and physical checks of the model itself.

All errors are against wB97X-D3(BJ)/def2-SVP, not against experiment.
    vertical IE = E(cation)  - E(singlet)   at the same geometry
    S-T gap     = E(triplet) - E(singlet)   at the same geometry
Reported over all geometries and, for test and held-out sets, over the xTB singlet minima
alone (one per molecule; the brief's main IE and S-T numbers).

Functions:
    state_errors      energy and force errors per state
    gap_errors        IE and S-T errors
    score             both, for one set
    physical_checks   energy-force consistency, invariance, state dependence
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mlipft.arms import Potential

NAMES = ("singlet", "cation", "triplet")


def state_errors(frames, energies, forces) -> dict:
    """MAE of energy (meV/atom) and of force components (meV/A), force RMSE, for each state and
    for all structures together."""
    out = {}
    for name in (*NAMES, "all"):
        idx = [i for i, f in enumerate(frames) if name in ("all", f.info["state"])]
        if not idx:
            continue
        de = np.array([(energies[i] - frames[i].info["REF_energy"]) / len(frames[i]) for i in idx])
        df = np.concatenate([(forces[i] - frames[i].arrays["REF_forces"]).ravel() for i in idx])
        out[name] = {"n": len(idx), "E_mae_meV_per_atom": 1000 * float(np.abs(de).mean()),
                     "F_mae_meV_A": 1000 * float(np.abs(df).mean()),
                     "F_rmse_meV_A": 1000 * float(np.sqrt((df**2).mean()))}
    return out


def gap_errors(frames, energies, minima_only: bool = False) -> dict:
    """IE and S-T errors in meV. A geometry without all three states is an error, not a skip."""
    groups: dict[tuple, dict] = {}
    for f, e in zip(frames, energies, strict=True):
        if minima_only and (f.info["source"], f.info["source_state"]) != ("min", "singlet"):
            continue
        groups.setdefault((f.info["mol_id"], int(f.info["geom_id"])), {})[f.info["state"]] = \
            (float(e), float(f.info["REF_energy"]), f.positions)
    out = {"n_geometries": len(groups)}
    for label, upper in (("IE", "cation"), ("ST", "triplet")):
        ref, pred = [], []
        for key, g in groups.items():
            if set(g) != set(NAMES) or not np.allclose(g[upper][2], g["singlet"][2]):
                raise ValueError(f"{key}: three states at one geometry expected, got {sorted(g)}")
            pred.append(g[upper][0] - g["singlet"][0])
            ref.append(g[upper][1] - g["singlet"][1])
        if ref:
            err = 1000 * (np.array(pred) - np.array(ref))
            out[label] = {"mae_meV": float(np.abs(err).mean()), "bias_meV": float(err.mean()),
                          "max_abs_meV": float(np.abs(err).max()),
                          "label_mean_eV": float(np.mean(ref)), "model_mean_eV": float(np.mean(pred))}
    return out


def score(frames, energies, forces) -> dict:
    return {"errors": state_errors(frames, energies, forces),
            "gaps_all": gap_errors(frames, energies),
            "gaps_minima": gap_errors(frames, energies, minima_only=True)}


def physical_checks(potential: Potential, frames, gaps: dict, seed: int = 0, h: float = 1e-3) -> dict:
    """Checks on the three states of the first geometry in `frames`, in float64:
      forces      equal minus the central finite difference of the energy (3 random
                  coordinates per state, < 5 meV/A)
      rotation    energy unchanged (< 0.1 meV), forces rotate with the molecule (< 1 meV/A)
      permutation relabelling the atoms changes nothing (same limits)
      states      the mean IE and S-T gap of the model on a whole set (`gaps`, from
                  gap_errors) are at least half of the label means; catches the collapse seen
                  with UMA-S (row 17), which a fixed 10 meV threshold missed"""
    pot = Potential(copy.deepcopy(potential.network).double(), potential.offset)
    key = (frames[0].info["mol_id"], frames[0].info["geom_id"])
    trio = [f for f in frames if (f.info["mol_id"], f.info["geom_id"]) == key]
    rng = np.random.default_rng(seed)
    e0, f0 = pot.predict(trio)

    worst = 0.0
    for at, f in zip(trio, f0):
        for _ in range(3):
            i, k = int(rng.integers(len(at))), int(rng.integers(3))
            moved = [at.copy(), at.copy()]
            moved[0].positions[i, k] += h
            moved[1].positions[i, k] -= h
            e, _ = pot.predict(moved)
            worst = max(worst, abs(-(e[0] - e[1]) / (2 * h) - f[i, k]))

    rot = Rotation.random(random_state=seed).as_matrix()
    turned = [f.copy() for f in trio]
    for f in turned:
        f.positions = f.positions @ rot.T
    e_r, f_r = pot.predict(turned)
    perm = rng.permutation(len(trio[0]))
    e_p, f_p = pot.predict([f[perm] for f in trio])

    def pair(e, f, expected):
        de = 1000 * float(np.abs(e - e0).max())
        df = 1000 * max(float(np.abs(a - b).max()) for a, b in zip(f, expected))
        return {"dE_meV": de, "dF_meV_A": df, "pass": bool(de < 0.1 and df < 1.0)}

    ratio = {k: gaps[k]["model_mean_eV"] / gaps[k]["label_mean_eV"] for k in ("IE", "ST")}
    out = {"geometry": f"{key[0]}_g{key[1]}",
           "forces": {"max_error_meV_A": 1000 * worst, "pass": bool(worst < 5e-3)},
           "rotation": pair(e_r, f_r, [f @ rot.T for f in f0]),
           "permutation": pair(e_p, f_p, [f[perm] for f in f0]),
           "states": {"model_over_label_gap": ratio, "pass": bool(min(ratio.values()) > 0.5)}}
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def ase_check(path, potential: Potential, frames) -> dict:
    """The exported file, used through ASE as in MD, must give the energies and forces of
    Potential once the state constant is added back. calc.reset() before every state: ASE
    otherwise returns the cached result of the previous state."""
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64")
    pot = Potential(copy.deepcopy(potential.network).double(), potential.offset)
    trio = frames[:3]
    e_ref, f_ref = pot.predict(trio)
    de = df = 0.0
    for at, e, f in zip(trio, e_ref, f_ref):
        a = at.copy()
        calc.reset()
        a.calc = calc
        constant = potential.offset["state"][NAMES.index(at.info["state"])]
        de = max(de, abs(a.get_potential_energy() + constant - e))
        df = max(df, float(np.abs(a.get_forces() - f).max()))
    torch.set_default_dtype(torch.float32)
    return {"dE_meV": 1000 * de, "dF_meV_A": 1000 * df, "pass": bool(de < 1e-4 and df < 1e-3)}
