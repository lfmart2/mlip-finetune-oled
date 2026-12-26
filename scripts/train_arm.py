"""Train one arm on one learning-curve subset with one seed. Same script for every arm.

Usage (repo root, env mace-cs; close Windows programs first, >= 8 GB free):
    export OMP_NUM_THREADS=8
    python scripts/train_arm.py --arm naive --n_geoms 67 --seed 0
    python scripts/train_arm.py --arm inhouse --n_geoms 67 --seed 0 --p1_run ~/mace-cs/runs/builtin_L1_s0

--n_geoms takes the first N selected training geometries (3 labels each): 17, 33, 67, 133, 333.
The same command, started again, continues from the last validation. Only training and
validation labels are read here; test and held-out sets are opened by evaluate_arm.py.

Writes runs/ft/<arm>_n<N>_s<seed>/: config.json (settings, offset, hashes, versions, CPU, RAM),
log.jsonl (one line per validation), best.pt (final weights), result.json (written last: its
presence means the run is complete). last.pt, needed only to resume, is deleted at the end.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mace  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from ase.io import read  # noqa: E402

from mlipft import arms  # noqa: E402
from mlipft.training import LEARNING_RATE, Protocol, Trainer  # noqa: E402

OMOL = Path("~/.cache/mace/MACE-omol-0-extra-large-1024.model").expanduser()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment() -> dict:
    import ase
    import e3nn

    def first(path, key):
        return next((line.split(":", 1)[1].strip() for line in open(path) if line.startswith(key)), "?")

    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip())
    return {"python": platform.python_version(), "torch": torch.__version__, "mace": mace.__version__,
            "e3nn": e3nn.__version__, "ase": ase.__version__, "numpy": np.__version__,
            "cpu": first("/proc/cpuinfo", "model name"), "ram": first("/proc/meminfo", "MemTotal"),
            "threads": torch.get_num_threads(), "host": platform.node(), "git_commit": git, "git_dirty": dirty}


def check_same_run(old: dict, new: dict) -> None:
    """A run can only be continued with the settings and data it was started with. `new` goes
    through JSON first, because `old` did (tuples become lists)."""
    new = json.loads(json.dumps(new))
    changed = [k for k in new if old.get(k) != new[k]]
    if changed:
        sys.exit(f"this run was started with different {changed}; use a new --out")


def starting_potential(args, train, offset: dict | None = None) -> tuple[arms.Potential, dict]:
    """Starting weights of the arm, with the offset fitted on the training subset. When a run
    is continued, its stored offset is used instead of a new fit."""
    record = {}
    if args.arm == "scratch":
        network = arms.new_scratch(train, args.seed)
    elif args.arm == "inhouse":
        if args.p1_run is None:
            sys.exit("--arm inhouse needs --p1_run")
        network, record["p1_offset"], p1_seed = arms.load_inhouse(args.p1_run)
        if p1_seed != args.seed:
            sys.exit(f"Project 1 run has seed {p1_seed}, this run seed {args.seed}; use the matching run")
        record["start_sha256"] = sha256(args.p1_run / "best_model.pt")
    else:
        record["start_sha256"] = sha256(args.omol)
        if record["start_sha256"] != arms.OMOL_SHA256:
            sys.exit(f"{args.omol} is not the MACE-OMOL-0 file used in this project")
        network, e0 = arms.load_omol(args.omol)
        record["omol_E0_eV"] = e0.tolist()
        if args.arm == "frozen":
            record["frozen_parameters"] = arms.freeze_lower_layers(network)
    pot = arms.Potential(network, offset)
    if offset:
        return pot, record
    labels = np.array([f.info["REF_energy"] for f in train])
    base = 0.0 if args.arm == "scratch" else pot.predict(train)[0]
    pot.offset = arms.fit_offset(train, labels - base, args.offset or arms.OFFSET_MODE[args.arm])
    record["offset"] = pot.offset
    residual = labels - base - arms.offset_energy(pot.offset, train)
    record["offset_residual_mae_eV"] = float(np.abs(residual).mean())
    return pot, record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=arms.ARMS, required=True)
    ap.add_argument("--n_geoms", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset", choices=["state", "element"], default=None,
                    help="only for the check of the offset form; default: the arm's own form")
    ap.add_argument("--data", type=Path, default=Path("data/labels"))
    ap.add_argument("--out", type=Path, default=Path("runs/ft"))
    ap.add_argument("--omol", type=Path, default=OMOL)
    ap.add_argument("--p1_run", type=Path, default=None)
    # changed only for code tests or for a deviation written in DECISIONS_LOG
    ap.add_argument("--lr", type=float, default=None)
    for name in ("max_steps", "stage_one_max", "eval_every", "patience"):
        ap.add_argument(f"--{name}", type=int, default=None)
    args = ap.parse_args()
    if args.p1_run:
        args.p1_run = args.p1_run.expanduser()

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    torch.manual_seed(args.seed)
    train = [f for f in read(args.data / "train.xyz", index=":") if f.info["order"] < args.n_geoms]
    val = read(args.data / "val.xyz", index=":")
    protocol = Protocol(lr=args.lr or LEARNING_RATE.get(args.arm, 0.0))
    protocol = replace(protocol, **{k: getattr(args, k) for k in
                                    ("max_steps", "stage_one_max", "eval_every", "patience")
                                    if getattr(args, k) is not None})

    run = args.out / (f"{args.arm}{'_offset-' + args.offset if args.offset else ''}_n{args.n_geoms}_s{args.seed}")
    run.mkdir(parents=True, exist_ok=True)
    if (run / "result.json").exists():
        print(f"{run} is already complete")
        return
    settings = {"arm": args.arm, "n_geoms": args.n_geoms, "seed": args.seed, "n_train": len(train),
                "n_val": len(val), "protocol": asdict(protocol),
                "data_sha256": {s: sha256(args.data / f"{s}.xyz") for s in ("train", "val")}}
    config_path = run / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        check_same_run(old, settings)
        pot, _ = starting_potential(args, train, old["offset"])
        print(f"{run}: continuing", flush=True)
    else:
        pot, record = starting_potential(args, train)
        net = pot.network
        config = {**settings, "p1_run": str(args.p1_run) if args.p1_run else None,
                  "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
                  "parameters": sum(p.numel() for p in net.parameters()),
                  "avg_num_neighbors": float(net.interactions[0].avg_num_neighbors),
                  "scale": float(net.scale_shift.scale), "shift": float(net.scale_shift.shift),
                  **record, "environment": environment()}
        config_path.write_text(json.dumps(config, indent=1) + "\n")
        print(f"{run}: {len(train)} training and {len(val)} validation structures, "
              f"{config['trainable']:,} of {config['parameters']:,} weights trained, "
              f"offset residual {record['offset_residual_mae_eV'] * 1000:.0f} meV", flush=True)

    if args.arm == "zeroshot":
        torch.save(pot.network.state_dict(), run / "best.pt")
        result = {"steps": 0, "stop_reasons": ["not trained"]}
    else:
        result = Trainer(pot, train, val, protocol, args.seed, run).fit()
    (run / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    (run / "last.pt").unlink(missing_ok=True)
    print(f"done: {result}")


if __name__ == "__main__":
    main()
