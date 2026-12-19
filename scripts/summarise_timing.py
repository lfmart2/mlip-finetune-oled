"""Turn one timed fine-tuning run into a gate row (Step 4 speed pilot).

Usage (repo root):
    python scripts/summarise_timing.py --tool mace --label omol_f64 \
        --steps runs/ft_timing/omol_f64/results/omol_f64_run-0_train.txt \
        --time runs/ft_timing/omol_f64/time.json --atoms runs/ft_timing/data/atoms.json
    python scripts/summarise_timing.py --tool uma --label uma_s \
        --steps runs/ft_timing/uma_s/uma.log \
        --time runs/ft_timing/uma_s/time.json --atoms runs/ft_timing/data/atoms.json

Reads the per-step training times (MACE results file or fairchem log), sums the steps of
the single pilot epoch, scales the sum to the full 999-structure training set (per
structure and per atom; the larger counts), takes the peak tree RSS from time_command.py,
and writes <run>/summary.json with the gate verdict. Steps are training steps only:
start-up, data loading, validation and checkpoint writing are excluded from the epoch time
and reported separately as wall time.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mlipft.ft_timing import extrapolate_epoch, gate_verdict, mace_step_times, uma_step_times  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tool", choices=["mace", "uma"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--steps", type=Path, required=True)
    ap.add_argument("--time", type=Path, required=True)
    ap.add_argument("--atoms", type=Path, required=True)
    ap.add_argument("--batch_size", type=int, required=True)
    ap.add_argument("--memory", choices=["ram", "gpu"], default="ram",
                    help="which peak the memory limit applies to: laptop RAM (row 4) or GPU memory (row 16)")
    ap.add_argument("--limit_gb", type=float, default=6.0)
    args = ap.parse_args()

    if args.tool == "mace":
        steps = mace_step_times(args.steps, epoch=0)
    else:
        steps = uma_step_times(args.steps.read_text())
    timing = json.loads(args.time.read_text())
    atoms = json.loads(args.atoms.read_text())
    if timing["returncode"] != 0:
        sys.exit(f"run failed (return code {timing['returncode']}); not summarised")

    n = atoms["pilot_structures"]
    full, ceil = n // args.batch_size, -(-n // args.batch_size)
    if len(steps) == full:          # last incomplete batch dropped (mace_run_train)
        n_trained = full * args.batch_size
    elif len(steps) == ceil:        # last batch kept, smaller
        n_trained = n
    else:
        sys.exit(f"{len(steps)} steps found, expected {full} or {ceil} for {n} structures "
                 f"at batch {args.batch_size}: not one complete epoch, not summarised")

    ext = extrapolate_epoch(float(np.sum(steps)), n_trained, atoms["pilot_atoms"], atoms["full_atoms"])
    peak = timing["peak_tree_rss_gb"] if args.memory == "ram" else timing.get("peak_gpu_used_gb")
    if peak is None:
        sys.exit("no GPU memory record in time.json (run time_command.py with --gpu)")
    verdict = gate_verdict(ext["epoch_hours_conservative"], peak, args.limit_gb)
    summary = {
        "label": args.label, "tool": args.tool, "batch_size": args.batch_size,
        "n_steps": len(steps),
        "step_seconds_median": float(np.median(steps)),
        "step_seconds_first": float(steps[0]),
        **ext,
        "wall_seconds_whole_run": timing["wall_seconds"],
        "peak_tree_rss_gb": timing["peak_tree_rss_gb"],
        "peak_system_increase_gb": timing["peak_system_increase_gb"],
        "max_single_process_rss_gb": timing["max_single_process_rss_gb"],
        "peak_gpu_used_gb": timing.get("peak_gpu_used_gb"), "gpu": timing.get("gpu"),
        "memory_gated": args.memory,
        "gate": verdict,
        "host": timing["host"], "env": timing["env"],
        "stand_in_labels": "Project 1 GFN2-xTB (timing only)",
    }
    out = args.time.parent / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.label}: {len(steps)} steps, {summary['seconds_per_structure']:.2f} s per structure, "
          f"epoch of {atoms['full_structures']} structures ~ {ext['epoch_hours_conservative']:.2f} h, "
          f"peak {args.memory.upper()} {peak:.2f} GB (limit {args.limit_gb:g}) -> gate {'PASS' if verdict['pass'] else 'FAIL'}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
