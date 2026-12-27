"""Zero-shot predictions of a published foundation model on the labelled sets (no training).

UMA-S needs its own environment, where MACE is not installed, so scoring is split in two:
this script (env uma) writes raw predictions; score_foundation.py (env mace-cs) fits the
reference energies and scores them with the same functions as every other arm.

Usage (repo root, env uma):
    export OMP_NUM_THREADS=8
    python scripts/predict_foundation.py                       # training and validation sets
    python scripts/predict_foundation.py --final               # test and held-out sets too

--final only when all training runs are finished (DECISIONS_LOG row 23). Writes
runs/uma/<split>.npz (energies in eV, forces in eV/A, structure keys) and <split>.json (model,
versions, SHA-256 of the labelled set). A finished split of the same data is skipped.
UMA (Meta FAIR Chemistry) is under the FAIR Chemistry License v1 and must be acknowledged.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from ase.io import read  # noqa: E402
from check_state_inputs import evaluate, make_calc  # noqa: E402


def predict_all(calc, frames, log=print):
    """Energy and forces of every structure in its own charge and spin state. `evaluate`
    calls calc.reset() before each one. The first structure is repeated at the end: a
    different energy would mean that a result of another state was reused."""
    energies, forces = [], []
    for i, f in enumerate(frames):
        e, g = evaluate(calc, f, int(f.info["total_charge"]), int(f.info["total_spin"]))
        energies.append(e)
        forces.append(g)
        if (i + 1) % 50 == 0:
            log(f"  {i + 1}/{len(frames)}", flush=True)
    first = frames[0]
    again, _ = evaluate(calc, first, int(first.info["total_charge"]), int(first.info["total_spin"]))
    if abs(again - energies[0]) > 5e-3:     # float32 resolves total energies to a few meV
        raise RuntimeError(f"repeated energy differs: {again} vs {energies[0]} eV")
    return np.array(energies), np.concatenate(forces)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["uma", "mace"], default="uma")
    ap.add_argument("--model", default="uma-s-1p2p1")
    ap.add_argument("--data", type=Path, default=Path("data/labels"))
    ap.add_argument("--out", type=Path, default=Path("runs/uma"))
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    calc = None
    for split in ("train", "val", "test", "heldout_scaffold") if args.final else ("train", "val"):
        path = args.data / f"{split}.xyz"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        meta = args.out / f"{split}.json"
        if meta.exists():
            old = json.loads(meta.read_text())
            if (old["data_sha256"], old["model"]) != (sha, args.model):
                sys.exit(f"{meta} belongs to other data or another model; use a new --out")
            print(f"{split}: already done")
            continue
        frames = read(path, index=":")
        print(f"{split}: {len(frames)} structures", flush=True)
        calc = calc or make_calc(args.backend, args.model)
        t0 = time.perf_counter()
        e, f = predict_all(calc, frames)
        np.savez(args.out / f"{split}.npz", energies=e, forces=f, n_atoms=[len(a) for a in frames],
                 keys=[f"{a.info['mol_id']}_g{a.info['geom_id']}_{a.info['state']}" for a in frames])
        versions = {}
        for name in ("fairchem-core", "mace-torch", "torch", "ase", "numpy"):
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                pass
        meta.write_text(json.dumps({"model": args.model, "backend": args.backend, "data_sha256": sha,
                                    "wall_s": round(time.perf_counter() - t0, 1), "versions": versions,
                                    "python": platform.python_version(), "host": platform.node(),
                                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}, indent=1) + "\n")
        print(f"{split}: done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
