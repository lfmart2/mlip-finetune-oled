"""DFT label files -> checked training, validation, test and held-out sets.

Input: one JSON file per geometry in data/dft/<split>/ (scripts/run_dft_labels.py) and the
geometry lists in data/selection/<split>.extxyz. Output: one labelled structure per state.

Two kinds of finding:
    error   the label cannot be used (wrong geometry, wrong method, failed calculation, forces
            that do not sum to zero ...). The whole geometry goes to the quarantine list with
            the reason, because IE and S-T gaps need all three states.
    flag    the label is kept but listed (for example high spin contamination).

Functions:
    check_record       errors and flags of one JSON record
    record_to_frames   one record -> three labelled ase.Atoms
    build_split        all records of one split; returns frames and a report
    cation_rule        DECISIONS_LOG row 3: one unstable cation -> every cation must be checked
    dev_split          code-test split of partial training labels, by molecule
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase import Atoms

from mlipft.dft_label import HARTREE_TO_EV, METHOD, STATES, cation_sampled

NET_FORCE_MAX = 5e-3      # eV/A, DECISIONS_LOG row 11
POSITION_TOL = 1e-6       # A
S2_FLAG = 0.1             # <S2> minus exact value above which a label is listed
FORCE_FLAG = 15.0         # eV/A
IE_RANGE = (4.0, 13.0)    # eV; outside -> listed, not removed
ST_RANGE = (0.0, 6.0)     # eV


def check_record(rec: dict, geom: Atoms) -> tuple[list[str], list[str]]:
    """Compare one label record with the selected geometry it should belong to.
    Returns (errors, flags); an empty error list means the label is usable."""
    errors, flags = [], []
    if rec["status"] != "ok":
        return [f"DFT status {rec['status']}: {rec.get('reason', '')}"], flags
    if rec["method"] != METHOD:
        errors.append(f"method {rec['method']} differs from {METHOD}")
    if rec["symbols"] != geom.get_chemical_symbols():
        errors.append("elements differ from the selection")
    elif not np.allclose(rec["positions_A"], geom.positions, rtol=0, atol=POSITION_TOL):
        errors.append("positions differ from the selection")
    if set(rec["states"]) != set(STATES):
        return errors + [f"states present: {sorted(rec['states'])}"], flags

    for name, (charge, mult) in STATES.items():
        s = rec["states"][name]
        f = np.asarray(s["forces_eV_per_A"], dtype=float)
        if (s["charge"], s["multiplicity"]) != (charge, mult):
            errors.append(f"{name}: charge/multiplicity {s['charge']}/{s['multiplicity']}")
        if f.shape != (len(geom), 3) or not np.isfinite(f).all() or not np.isfinite(s["energy_eV"]):
            errors.append(f"{name}: forces or energy missing or not finite")
            continue
        if abs(s["energy_eV"] - s["energy_Eh"] * HARTREE_TO_EV) > 1e-6:
            errors.append(f"{name}: energy_eV and energy_Eh disagree")
        net = float(np.abs(f.sum(axis=0)).max())
        if net > NET_FORCE_MAX:
            errors.append(f"{name}: net force {net * 1000:.1f} meV/A")
        if s["stability_checked"] and not s["stability_rounds"][-1]:
            errors.append(f"{name}: final solution unstable")
        if np.abs(f).max() > FORCE_FLAG:
            flags.append(f"{name}: largest force component {np.abs(f).max():.1f} eV/A")
        if s["s2"] - s["s2_exact"] > S2_FLAG:
            flags.append(f"{name}: <S2> excess {s['s2'] - s['s2_exact']:.3f}")
    if not rec["states"]["triplet"]["stability_checked"]:
        errors.append("triplet: no stability check (row 3)")
    if cation_sampled(rec["mol_id"], rec["geom_id"]) and not rec["states"]["cation"]["stability_checked"]:
        errors.append("cation: in the 20% sample but no stability check (row 3)")

    e = {k: v["energy_eV"] for k, v in rec["states"].items()}
    for label, gap, (lo, hi) in (("vertical IE", e["cation"] - e["singlet"], IE_RANGE),
                                 ("S-T gap", e["triplet"] - e["singlet"], ST_RANGE)):
        if not lo < gap < hi:
            flags.append(f"{label} {gap:.2f} eV outside {lo}-{hi} eV")
    return errors, flags


def record_to_frames(rec: dict, geom: Atoms) -> list[Atoms]:
    """Three ase.Atoms (singlet, cation, triplet) with energy (eV) and forces (eV/A).
    total_charge/total_spin are MACE's names, charge/spin those of the ASE calculators; spin
    is the multiplicity 2S+1 in both."""
    frames = []
    for name, (charge, mult) in STATES.items():
        s = rec["states"][name]
        at = Atoms(rec["symbols"], positions=geom.positions.copy())
        at.info.update(mol_id=rec["mol_id"], geom_id=int(rec["geom_id"]), order=int(geom.info["order"]),
                       source=str(geom.info["source"]), source_state=str(geom.info.get("source_state")),
                       state=name, total_charge=charge, total_spin=mult, charge=charge, spin=mult,
                       REF_energy=float(s["energy_eV"]))
        at.arrays["REF_forces"] = np.asarray(s["forces_eV_per_A"], dtype=float)
        frames.append(at)
    return frames


def build_split(selection: list[Atoms], label_dir: Path) -> tuple[list[Atoms], dict]:
    """Match every selected geometry with its label file, check it, and convert it.
    Every geometry ends up in exactly one of: used, missing, quarantined. Files that match
    no selected geometry are an error, because they mean the folders were mixed up."""
    frames, report = [], {"used": [], "missing": [], "quarantined": {}, "flags": {},
                          "cations_checked": [], "cations_unchecked": [], "cations_unstable": []}
    expected = set()
    for geom in sorted(selection, key=lambda g: int(g.info["order"])):
        key = f"{geom.info['mol_id']}_g{int(geom.info['geom_id'])}"
        expected.add(key)
        path = Path(label_dir) / f"{key}.json"
        if not path.exists():
            report["missing"].append(key)
            continue
        rec = json.loads(path.read_text())
        errors, flags = check_record(rec, geom)
        if errors:
            report["quarantined"][key] = errors
            continue
        if flags:
            report["flags"][key] = flags
        cation = rec["states"]["cation"]
        report["cations_checked" if cation["stability_checked"] else "cations_unchecked"].append(key)
        if False in cation["stability_rounds"]:
            report["cations_unstable"].append(
                f"{key} (lowered by {cation['lowering_by_stability_meV']:.0f} meV)")
        report["used"].append(key)
        frames += record_to_frames(rec, geom)
    extra = {p.stem for p in Path(label_dir).glob("*.json")} - expected
    if extra:
        raise ValueError(f"{label_dir}: files not in the selection: {sorted(extra)[:5]}")
    return frames, report


def cation_rule(reports: dict[str, dict]) -> dict:
    """Row 3: 20% of cations are checked, 'extended to all cations if any is unstable'.
    The rule is violated if an unstable cation was found while others remain unchecked."""
    unstable = [k for r in reports.values() for k in r["cations_unstable"]]
    unchecked = [k for r in reports.values() for k in r["cations_unchecked"]]
    return {"unstable": unstable, "n_checked": sum(len(r["cations_checked"]) for r in reports.values()),
            "n_unchecked": len(unchecked), "satisfied": not (unstable and unchecked)}


def dev_split(frames: list[Atoms], every: int = 5) -> tuple[list[Atoms], list[Atoms]]:
    """Code tests only: every fifth molecule becomes a stand-in validation set (no molecule in
    both parts). Orders are renumbered from 0 so that learning-curve prefixes work."""
    mols = sorted({f.info["mol_id"] for f in frames})
    held = set(mols[::every])
    parts = [f.copy() for f in frames if f.info["mol_id"] not in held], \
            [f.copy() for f in frames if f.info["mol_id"] in held]
    for part in parts:
        rank = {o: i for i, o in enumerate(sorted({f.info["order"] for f in part}))}
        for f in part:
            f.info["order"] = rank[f.info["order"]]
    return parts
