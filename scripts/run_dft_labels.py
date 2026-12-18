"""Label selected geometries with DFT (three states, energies and forces); resumable.

Usage (repo root; ChemCompute, laptop or AWS; env with pyscf + pyscf-dispersion + ase):
    export OPENBLAS_NUM_THREADS=1
    python scripts/run_dft_labels.py --pilot --machine chemcompute --threads 4
    python scripts/run_dft_labels.py --split train --orders 0-99 --machine aws-m7i-flex.large --threads 2

--pilot picks three geometries from data/selection: the fewest atoms, the median and the
most atoms over all splits (ties: first in split order). --orders takes "0-99" or "3,7,12".

Writes data/dft/<split>/<mol_id>_g<geom_id>.json per geometry (the three states, forces
in eV/A, timings, environment). A geometry that fails is written with status
"quarantined" and its reason, and also appended to data/dft/quarantine.jsonl. A geometry
whose file exists is skipped, so a stopped run is resumed by starting it again.
"""

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ase.io import read  # noqa: E402

from mlipft.dft_label import METHOD, label_geometry  # noqa: E402

SPLITS = ("train", "val", "test", "heldout_scaffold")


def parse_orders(text: str) -> list[int]:
    """'0-3' -> [0, 1, 2, 3]; '3,7' -> [3, 7]."""
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",")]


def pick_pilot(by_split: dict) -> list[tuple[str, object]]:
    """Smallest, median and largest geometry (by atom count) over all splits."""
    flat = [(split, at) for split in SPLITS for at in by_split[split]]
    ranked = sorted(flat, key=lambda pair: len(pair[1]))   # stable sort keeps split order on ties
    return [ranked[0], ranked[len(ranked) // 2], ranked[-1]]


def environment(machine: str) -> dict:
    import numpy
    import pyscf
    from pyscf import lib

    cpu = platform.processor()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"machine": machine, "host": socket.gethostname(), "cpu": cpu, "nproc": os.cpu_count(),
            "pyscf_threads": lib.num_threads(), "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "pyscf": pyscf.__version__, "numpy": numpy.__version__, "python": platform.python_version()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selection", type=Path, default=Path("data/selection"))
    ap.add_argument("--out", type=Path, default=Path("data/dft"))
    ap.add_argument("--split", choices=SPLITS)
    ap.add_argument("--orders", type=str, help='"0-99" or "3,7,12" (selection order)')
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--machine", required=True, help="chemcompute, laptop, aws-<instance type>")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    from pyscf import lib
    if args.threads:
        lib.num_threads(args.threads)
    by_split = {s: read(args.selection / f"{s}.extxyz", index=":") for s in SPLITS}
    if args.pilot:
        jobs = pick_pilot(by_split)
    elif args.split and args.orders:
        wanted = set(parse_orders(args.orders))
        jobs = [(args.split, at) for at in by_split[args.split] if int(at.info["order"]) in wanted]
    else:
        raise SystemExit("give --pilot, or --split with --orders")

    env = environment(args.machine)
    print(json.dumps(env), flush=True)
    for split, at in jobs:
        mol_id, geom_id = str(at.info["mol_id"]), int(at.info["geom_id"])
        target = args.out / split / f"{mol_id}_g{geom_id}.json"
        if target.exists():
            print(f"skip {target} (exists)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"--- {split} {mol_id} g{geom_id}: {len(at)} atoms", flush=True)
        t0 = time.perf_counter()
        result = label_geometry(at.get_chemical_symbols(), at.positions, mol_id, geom_id)
        record = {
            "mol_id": mol_id, "geom_id": geom_id, "split": split, "order": int(at.info["order"]),
            "smiles": str(at.info.get("smiles")), "symbols": at.get_chemical_symbols(),
            "positions_A": at.positions.tolist(), "method": METHOD, **result,
            "wall_total_s": round(time.perf_counter() - t0, 1), "environment": env,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record))
        tmp.rename(target)                       # written last: a partial file never counts
        if result["status"] != "ok":
            with open(args.out / "quarantine.jsonl", "a") as fh:
                fh.write(json.dumps({k: record[k] for k in ("mol_id", "geom_id", "split", "reason")}) + "\n")
        for st, r in result["states"].items():
            print(f"    {st:8s} E {r['energy_Eh']:.8f} Eh  <S2> {r['s2']:.3f}  Newton {r['newton_fallback']}  "
                  f"stability {r['stability_rounds']}  wall {r['wall_s']}", flush=True)
        print(f"    status {result['status']} {result.get('reason', '')}  total {record['wall_total_s']} s", flush=True)


if __name__ == "__main__":
    main()
