"""Independent checks of a base or fine-tuned model before its timings or results count.

Usage (repo root):
    # MACE-OMOL-0, env mace-cs
    python scripts/check_state_inputs.py --backend mace --model ~/.cache/mace/MACE-omol-0-extra-large-1024.model
    python scripts/check_state_inputs.py --backend mace --model runs/ft_timing/omol_f64/omol_f64.model
    # UMA-S, env uma
    python scripts/check_state_inputs.py --backend uma --model uma-s-1p2p1
    python scripts/check_state_inputs.py --backend uma --model $(find runs/ft_timing/uma_s_b4 -name inference_ckpt.pt -path '*final*')

On the first test geometry (a molecule never used in the pilot fine-tuning) it checks:
  1. charge and spin reach the model: singlet, cation and triplet energies at the same
     geometry differ pairwise by more than 10 meV;
  2. no stale cache: the singlet energy computed again after the other states, with
     calc.reset() before every state change, equals the first singlet energy (1e-6 eV);
  3. energy-force consistency: forces equal minus the central finite difference of the
     energy (h = 1e-3 A for MACE in float64, 1e-2 A for UMA in float32) on 3 seeded
     coordinates, within 5 meV/A, in every state;
  4. rotation invariance: energy unchanged (1e-4 eV) and forces rotate with the molecule
     (1e-3 eV/A) under a seeded random rotation.
Writes a JSON record next to the model (or under runs/state_checks/ for named models) and
exits with status 1 if any check fails.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from scipy.spatial.transform import Rotation

STATES = (("singlet", 0, 1), ("cation", 1, 2), ("triplet", 0, 3))


def make_calc(backend: str, model: str, device: str = "cpu"):
    if backend == "mace":
        import mace  # noqa: F401  (import mace before e3nn.o3)
        from mace.calculators import MACECalculator, mace_omol
        if Path(model).name.startswith("MACE-omol-0"):
            return mace_omol(model=model, device=device, default_dtype="float64")
        return MACECalculator(model_paths=model, device=device, default_dtype="float64")
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.calculate import pretrained_mlip
    from fairchem.core.units.mlip_unit import load_predict_unit
    if Path(model).suffix == ".pt":   # fine-tuned: <run_dir>/.../checkpoints/final/inference_ckpt.pt
        unit = load_predict_unit(model, inference_settings="batch", device=device)
    else:
        unit = pretrained_mlip.get_predict_unit(model, inference_settings="batch", device=device)
    return FAIRChemCalculator(unit, task_name="omol")


def evaluate(calc, atoms, charge, mult):
    """Energy (eV) and forces (eV/A) in one state; reset first so no cached result is reused."""
    a = atoms.copy()
    a.info.update(charge=charge, spin=mult, total_charge=charge, total_spin=mult)
    calc.reset()
    a.calc = calc
    return float(a.get_potential_energy()), np.array(a.get_forces())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["mace", "uma"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--geometry", type=Path, default=Path("data/selection/test.extxyz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--h", type=float, default=None,
                    help="finite-difference step in A (default 1e-3 for mace, run in float64; "
                         "1e-2 for uma, which runs in float32, where 1e-3 is below its energy resolution)")
    args = ap.parse_args()

    atoms = read(args.geometry, index=0)
    calc = make_calc(args.backend, args.model, args.device)
    rng = np.random.default_rng(args.seed)
    rec = {"backend": args.backend, "model": args.model, "device": args.device,
           "geometry": f"{args.geometry}#0 {atoms.info.get('mol_id')} g{atoms.info.get('geom_id')}",
           "n_atoms": len(atoms), "checks": {}}

    # 1 + 2: state reaches the model; no stale cache
    res = {s: evaluate(calc, atoms, q, m) for s, q, m in STATES}
    e = {s: res[s][0] for s in res}
    e_again, _ = evaluate(calc, atoms, 0, 1)
    gaps = {"cation-singlet": e["cation"] - e["singlet"], "triplet-singlet": e["triplet"] - e["singlet"],
            "cation-triplet": e["cation"] - e["triplet"]}
    rec["energies_eV"] = e
    rec["checks"]["states_differ"] = {"gaps_eV": gaps, "pass": bool(all(abs(g) > 0.01 for g in gaps.values()))}
    rec["checks"]["no_stale_cache"] = {"diff_eV": e_again - e["singlet"],
                                       "pass": bool(abs(e_again - e["singlet"]) < 1e-6)}

    # 3: energy-force consistency, central differences
    h = args.h if args.h is not None else (1e-3 if args.backend == "mace" else 1e-2)
    fd = {}
    coords = [(int(rng.integers(len(atoms))), int(rng.integers(3))) for _ in range(3)]
    worst = 0.0
    for s, q, m in STATES:
        f = res[s][1]
        errs = []
        for i, k in coords:
            ap_, am_ = atoms.copy(), atoms.copy()
            ap_.positions[i, k] += h
            am_.positions[i, k] -= h
            dfd = -(evaluate(calc, ap_, q, m)[0] - evaluate(calc, am_, q, m)[0]) / (2 * h)
            errs.append(abs(dfd - f[i, k]))
        fd[s] = max(errs) * 1000
        worst = max(worst, max(errs))
    rec["checks"]["energy_force_consistency"] = {"h_A": h, "coords": coords, "max_err_meV_per_A": fd,
                                                 "pass": bool(worst < 5e-3)}

    # 4: rotation invariance (singlet)
    R = Rotation.random(random_state=args.seed).as_matrix()
    rot = atoms.copy()
    rot.positions = (atoms.positions - atoms.positions.mean(0)) @ R.T
    e_r, f_r = evaluate(calc, rot, 0, 1)
    de = e_r - e["singlet"]
    df = float(np.abs(f_r - res["singlet"][1] @ R.T).max())
    rec["checks"]["rotation_invariance"] = {"dE_eV": de, "max_dF_eV_per_A": df,
                                            "pass": bool(abs(de) < 1e-4 and df < 1e-3)}

    ok = all(c["pass"] for c in rec["checks"].values())
    rec["all_pass"] = ok
    mp = Path(args.model).expanduser()
    out = (mp.parent if mp.exists() and "cache" not in str(mp) else Path("runs/state_checks"))
    out.mkdir(parents=True, exist_ok=True)
    tag = (mp.parent.parent.parent.name if mp.name == "inference_ckpt.pt"
           else mp.stem if mp.exists() else args.model)
    if args.device != "cpu":
        tag += f"_{args.device}"
    path = out / f"state_check_{args.backend}_{tag}.json"
    path.write_text(json.dumps(rec, indent=2, default=lambda o: o.item()) + "\n")
    for name, c in rec["checks"].items():
        print(f"{name:26s} {'PASS' if c['pass'] else 'FAIL'}")
    print("gaps (eV): " + ", ".join(f"{k} {v:.3f}" for k, v in gaps.items()))
    print(f"written {path}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
