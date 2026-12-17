"""Write the geometries that will get DFT labels, from the Project 1 xTB split files.

Usage (repo root, env mace-cs):
    python scripts/select_geometries.py --p1 ~/mace-cs/data/splits --out data/selection

Writes
    data/selection/<split>.extxyz   the chosen geometries in selection order (positions only;
                                    info: mol_id, geom_id, order, source, source_state,
                                    smiles, Project 1 hashes)
    data/selection/selection.json   counts, seed, settings, learning-curve subsets, every
                                    excluded geometry with its reason, SHA-256 of each input
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ase import Atoms  # noqa: E402
from ase.io import read, write  # noqa: E402

from mlipft.selection import group_geometries, select_split  # noqa: E402

# Revised brief (DECISIONS_LOG rows 2 and 10): geometries per split and how each molecule starts.
PLAN = {
    "train": {"n": 333, "start": "random"},
    "val": {"n": 33, "start": "random"},
    "test": {"n": 67, "start": "min"},
    "heldout_scaffold": {"n": 67, "start": "min"},
}
SUBSETS = (17, 33, 67, 133, 333)  # train geometries; x 3 states ~ 50, 100, 200, 400, 1,000 labels
SEED = 0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--p1", type=Path, required=True, help="Project 1 data/splits folder")
    ap.add_argument("--out", type=Path, default=Path("data/selection"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {"seed": SEED, "plan": PLAN, "train_subsets_geometries": SUBSETS,
               "inputs": {}, "splits": {}, "excluded": {}}
    seen_molecules = {}
    for split, cfg in PLAN.items():
        src = args.p1 / f"{split}.extxyz"
        summary["inputs"][src.name] = sha256(src)
        geoms, excluded = group_geometries(read(src, index=":"))
        chosen = select_split(geoms, cfg["n"], cfg["start"], SEED)

        mols = {g["mol_id"] for g in chosen}
        for other, other_mols in seen_molecules.items():   # no molecule may be in two splits
            if mols & other_mols:
                raise RuntimeError(f"{split} and {other} share molecules {sorted(mols & other_mols)}")
        seen_molecules[split] = mols

        frames = []
        for g in chosen:
            at = Atoms(g["symbols"], positions=g["positions"])
            at.info.update({k: g[k] for k in ("mol_id", "geom_id", "order", "source", "source_state", "smiles")})
            at.info.update({f"p1_hash_{s}": h for s, h in g["p1_hashes"].items()})
            frames.append(at)
        write(args.out / f"{split}.extxyz", frames, format="extxyz")

        summary["splits"][split] = {
            "geometries": len(chosen), "labels": 3 * len(chosen), "molecules": len(mols),
            "available_geometries": len(geoms),
            "sources": {s: sum(g["source"] == s for g in chosen) for s in sorted({g["source"] for g in chosen})},
            "atoms_min_max": [min(len(g["symbols"]) for g in chosen), max(len(g["symbols"]) for g in chosen)],
        }
        summary["excluded"][split] = excluded
        print(f"{split}: {len(chosen)} geometries from {len(mols)} molecules "
              f"({len(geoms)} available, {len(excluded)} excluded)")

    (args.out / "selection.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {args.out}/selection.json")


if __name__ == "__main__":
    main()
