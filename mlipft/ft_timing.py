"""Fine-tuning speed pilot (Step 4; DECISIONS_LOG row 4 gate).

Question: can one fine-tuning epoch over 1,000 structures run on the laptop in at most
1 h with peak RAM at most 6 GB? We time a short real fine-tuning run with each tool's own
command-line trainer (mace_run_train for MACE-OMOL-0, fairchem for UMA-S) on the first
33 training geometries x 3 states = 99 structures, then scale the time to the full
training set (333 geometries x 3 states = 999 structures).

Stand-in labels. DFT labels are still being computed, so the pilot uses the Project 1
GFN2-xTB energies and forces of the same geometries (as the review planned). The cost of a
training step does not depend on the label values, so the timing is valid; no accuracy
from these runs is ever reported.

Functions:
    labelled_frames      selection geometries + Project 1 xTB records -> 3 labelled
                         structures per geometry (charge and multiplicity set)
    write_mace_xyz       extxyz with the keys mace_run_train reads
    write_uma_files      one extxyz per structure with a SinglePointCalculator, the format
                         fairchem's create_uma_finetune_dataset.py reads
    mace_step_times      per-step training times from mace_run_train's results/*_train.txt
    uma_step_times       per-step training times from the fairchem log (print_every=1)
    extrapolate_epoch    seconds for the full training set, scaled per structure and per atom
    gate_verdict         compare with the pre-set gate (<= 1 h, <= 6 GB)
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

# (state, total charge, spin multiplicity 2S+1); same convention as Project 1 and OMol25.
STATES = (("singlet", 0, 1), ("cation", 1, 2), ("triplet", 0, 3))

GATE_HOURS = 1.0  # DECISIONS_LOG row 4, fixed 2026-12-17 before any result
GATE_GB = 6.0


def labelled_frames(selection, p1_frames, n_geoms: int, atol: float = 1e-6) -> list[Atoms]:
    """Return 3 * n_geoms labelled structures for the first n_geoms selection geometries.

    selection : Atoms list from data/selection/<split>.extxyz, in selection order (positions
                only; info has mol_id and geom_id).
    p1_frames : Project 1 labelled Atoms (info: mol_id, geom_id, state, REF_energy;
                arrays: REF_forces).
    Each output structure carries REF_energy, REF_forces, total_charge, total_spin (the
    mace_run_train keys) and charge, spin (the keys ASE calculators of MACE-OMOL-0 and
    UMA read). Raises KeyError if a state record is missing and ValueError if its
    elements or coordinates differ from the selection geometry or if it is duplicated,
    so a wrong match can never pass silently.
    """
    if n_geoms > len(selection):
        raise ValueError(f"asked for {n_geoms} geometries, selection has {len(selection)}")
    index: dict[tuple, list] = {}
    for at in p1_frames:
        key = (str(at.info["mol_id"]), int(at.info["geom_id"]), str(at.info["state"]))
        index.setdefault(key, []).append(at)

    out = []
    for geom in selection[:n_geoms]:
        mol_id, geom_id = str(geom.info["mol_id"]), int(geom.info["geom_id"])
        for state, charge, mult in STATES:
            recs = index[(mol_id, geom_id, state)]
            if len(recs) != 1:
                raise ValueError(f"duplicate Project 1 record {(mol_id, geom_id, state)}")
            rec = recs[0]
            if rec.get_chemical_symbols() != geom.get_chemical_symbols() or not np.allclose(
                rec.positions, geom.positions, atol=atol
            ):
                raise ValueError(f"{mol_id} g{geom_id} {state}: Project 1 record differs from selection")
            at = Atoms(geom.get_chemical_symbols(), positions=geom.positions.copy())
            at.info.update(
                mol_id=mol_id, geom_id=geom_id, state=state,
                REF_energy=float(rec.info["REF_energy"]),
                total_charge=charge, total_spin=mult, charge=charge, spin=mult,
            )
            at.arrays["REF_forces"] = np.asarray(rec.arrays["REF_forces"], dtype=float).copy()
            out.append(at)
    return out


def write_mace_xyz(frames, path: Path) -> None:
    """Write frames as extxyz for mace_run_train (REF_energy, REF_forces, total_charge,
    total_spin are written from info/arrays as plain columns, no calculator)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, frames, format="extxyz")


def write_uma_files(frames, folder: Path) -> None:
    """Write one extxyz per structure with energy and forces in a SinglePointCalculator
    and only charge and spin in info (fairchem stores info in its ASE database and reads
    charge and spin back for the omol task)."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        at = Atoms(f.get_chemical_symbols(), positions=f.positions)
        at.info = {"charge": int(f.info["charge"]), "spin": int(f.info["spin"])}
        at.calc = SinglePointCalculator(at, energy=f.info["REF_energy"], forces=f.arrays["REF_forces"])
        write(folder / f"{i:04d}_{f.info['mol_id']}_g{f.info['geom_id']}_{f.info['state']}.extxyz",
              at, format="extxyz")


def mace_step_times(results_txt: Path, epoch: int | None = None) -> list[float]:
    """Seconds per optimiser step, from the JSON lines mace_run_train writes to
    results/<name>_run-<seed>_train.txt (lines with "mode": "opt"; each has "time", the
    wall time of forward + forces + backward + optimiser step for one batch).
    If epoch is given, keep only that epoch."""
    times = []
    for line in Path(results_txt).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("mode") == "opt" and (epoch is None or rec.get("epoch") == epoch):
            times.append(float(rec["time"]))
    return times


_UMA_DICT = re.compile(r"(\{'train/loss'.*\})")


def uma_step_times(log_text: str) -> list[float]:
    """Seconds per optimiser step from a fairchem fine-tuning log run with
    runner.train_eval_unit.print_every=1. fairchem logs one dict per step with
    'train/num_samples_on_rank' and 'train/samples_per_second(approx)'; their ratio is
    the wall time since the previous step (the first step also includes start-up of the
    training loop, so it is kept: conservative)."""
    times = []
    for line in log_text.splitlines():
        m = _UMA_DICT.search(line)
        if not m:
            continue
        d = ast.literal_eval(m.group(1))
        n = d["train/num_samples_on_rank"]
        rate = d["train/samples_per_second(approx)"]
        times.append(float(n) / float(rate))
    return times


def extrapolate_epoch(step_seconds: float, n_trained: int, pilot_atoms: list[int],
                      full_atoms: list[int]) -> dict:
    """Scale the summed training-step time of the pilot epoch to the full training set.

    n_trained is the number of structures the steps actually saw (n_steps x batch size):
    mace_run_train drops the last incomplete batch, so it can be below len(pilot_atoms).
    per_structure: step_seconds / n_trained * n_full
    per_atom:      step_seconds / (mean pilot atoms x n_trained) * atoms_full (the cost of a
                   step grows about linearly with atoms for molecules of this size)
    The gate uses the larger of the two (conservative)."""
    n_p, n_f = len(pilot_atoms), len(full_atoms)
    if not 0 < n_trained <= n_p:
        raise ValueError(f"n_trained={n_trained} must be in 1..{n_p}")
    a_trained = float(np.mean(pilot_atoms)) * n_trained
    a_f = int(np.sum(full_atoms))
    per_structure = step_seconds / n_trained * n_f
    per_atom = step_seconds / a_trained * a_f
    return {
        "pilot_structures": n_p, "trained_structures": n_trained,
        "pilot_mean_atoms": float(np.mean(pilot_atoms)),
        "full_structures": n_f, "full_atoms": a_f, "full_mean_atoms": a_f / n_f,
        "pilot_step_seconds": step_seconds,
        "seconds_per_structure": step_seconds / n_trained,
        "epoch_seconds_per_structure_scaling": per_structure,
        "epoch_seconds_per_atom_scaling": per_atom,
        "epoch_hours_conservative": max(per_structure, per_atom) / 3600.0,
    }


def gate_verdict(epoch_hours: float, peak_gb: float, limit_gb: float = GATE_GB) -> dict:
    """Pass only if both limits hold (row 4: <= 1 h per 1,000-structure epoch, <= 6 GB of
    laptop RAM; row 16 sets the memory limit for the GPU run to the GPU's own memory)."""
    time_ok = bool(epoch_hours <= GATE_HOURS)
    ram_ok = bool(peak_gb <= limit_gb)
    return {"epoch_hours": float(epoch_hours), "peak_gb": float(peak_gb), "limit_gb": float(limit_gb),
            "time_ok": time_ok, "ram_ok": ram_ok, "pass": time_ok and ram_ok}
