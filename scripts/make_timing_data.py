"""Build the stand-in data sets for the fine-tuning speed pilot (Step 4).

Usage (repo root, env mace-cs; a few seconds):
    python scripts/make_timing_data.py --p1 ~/mace-cs/data/splits --out runs/ft_timing/data

Takes the first 33 training geometries (the 100-label learning-curve subset, x 3 states =
99 structures) and the first 4 validation geometries (12 structures) from data/selection,
attaches the Project 1 GFN2-xTB energies and forces of the same geometries as stand-in
labels, and writes
    <out>/mace/train.xyz, <out>/mace/val.xyz      for mace_run_train
    <out>/uma/train/*.extxyz, <out>/uma/val/*.extxyz   for create_uma_finetune_dataset.py
    <out>/atoms.json   atom counts of the pilot set and of the full 333-geometry training
                       set (999 structures), used to scale the timing; SHA-256 of inputs
Stand-in labels are for timing only; no accuracy from them is reported.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ase.io import read  # noqa: E402

from mlipft.ft_timing import labelled_frames, write_mace_xyz, write_uma_files  # noqa: E402

N_TRAIN_GEOMS = 33  # learning-curve subset "100 labels" (selection.json train_subsets_geometries)
N_VAL_GEOMS = 4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--p1", type=Path, required=True, help="Project 1 data/splits folder")
    ap.add_argument("--selection", type=Path, default=Path("data/selection"))
    ap.add_argument("--out", type=Path, default=Path("runs/ft_timing/data"))
    args = ap.parse_args()

    record = {"n_train_geoms": N_TRAIN_GEOMS, "n_val_geoms": N_VAL_GEOMS, "inputs": {}}
    sets = {}
    for split, n in (("train", N_TRAIN_GEOMS), ("val", N_VAL_GEOMS)):
        sel_path = args.selection / f"{split}.extxyz"
        p1_path = args.p1 / f"{split}.extxyz"
        record["inputs"][str(sel_path)] = sha256(sel_path)
        record["inputs"][str(p1_path)] = sha256(p1_path)
        selection = read(sel_path, index=":")
        frames = labelled_frames(selection, read(p1_path, index=":"), n)
        write_mace_xyz(frames, args.out / "mace" / f"{split}.xyz")
        write_uma_files(frames, args.out / "uma" / split)
        sets[split] = (selection, frames)
        print(f"{split}: {len(frames)} structures from {n} geometries")

    full_train = sets["train"][0]
    record["pilot_atoms"] = [len(f) for f in sets["train"][1]]
    record["full_atoms"] = [len(g) for g in full_train for _ in range(3)]
    record["pilot_structures"] = len(record["pilot_atoms"])
    record["full_structures"] = len(record["full_atoms"])
    (args.out / "atoms.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"pilot {record['pilot_structures']} structures, {sum(record['pilot_atoms'])} atoms; "
          f"full {record['full_structures']} structures, {sum(record['full_atoms'])} atoms")


if __name__ == "__main__":
    main()
