"""Run one command and record its wall time and peak memory (Step 4 speed pilot).

Usage (repo root):
    python scripts/time_command.py --out runs/ft_timing/omol_f64/time.json -- <command ...>

Memory is sampled every 0.5 s in two ways:
  tree_rss   sum of VmRSS over the command and all its child processes (/proc/<pid>/status);
             this is the number compared with the 6 GB gate
  system     MemTotal - MemAvailable of the whole WSL VM (/proc/meminfo), minus its value
             just before the start; a cross-check that also sees page cache and other load
With --timeline, every sample is also written to a CSV, to see which phase (model
loading, training steps, final evaluation, saving) sets the peak.
The kernel's own peak for the largest single process (ru_maxrss) is recorded too.
Sampling every 0.5 s can miss a peak shorter than that, so the result is a lower bound on
the true peak; the training loop runs for minutes at a steady footprint, so the gap is
small, and ru_maxrss (exact, per process) bounds it from the other side for a single process.

The JSON also records the host (CPU model, logical CPUs, MemTotal), thread-related
environment variables and the exact command, so the timing can be reproduced.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def read_meminfo_kb(text: str) -> dict:
    """Parse /proc/meminfo text into {field: kB}."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            out[parts[0][:-1]] = int(parts[1])
    return out


def used_kb() -> int:
    m = read_meminfo_kb(Path("/proc/meminfo").read_text())
    return m["MemTotal"] - m["MemAvailable"]


def children_map() -> dict[int, list[int]]:
    """{parent pid: [child pids]} for every process visible in /proc."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
        except OSError:
            continue
        # field 4 (ppid) comes after the command name in parentheses, which may contain spaces
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        kids.setdefault(ppid, []).append(int(d))
    return kids


def tree_pids(root: int, kids: dict[int, list[int]]) -> list[int]:
    """root and all its descendants."""
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def vmrss_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def lscpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--timeline", type=Path, default=None,
                    help="optional CSV of (seconds since start, tree RSS GB) at every sample")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("no command given after --")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    base_used = used_kb()
    peak = {"tree_rss_kb": 0, "system_used_kb": 0}
    start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    proc = subprocess.Popen(cmd)
    stop = threading.Event()
    timeline = []

    def sample():
        while not stop.is_set():
            pids = tree_pids(proc.pid, children_map())
            rss = sum(vmrss_kb(p) for p in pids)
            timeline.append((time.perf_counter() - start, rss / 1024**2))
            peak["tree_rss_kb"] = max(peak["tree_rss_kb"], rss)
            peak["system_used_kb"] = max(peak["system_used_kb"], used_kb() - base_used)
            stop.wait(args.interval)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    rc = proc.wait()
    wall = time.perf_counter() - start
    stop.set()
    t.join()

    if args.timeline is not None:
        args.timeline.write_text("seconds,tree_rss_gb\n"
                                 + "".join(f"{t:.1f},{g:.3f}\n" for t, g in timeline))
    mem = read_meminfo_kb(Path("/proc/meminfo").read_text())
    rec = {
        "command": cmd,
        "returncode": rc,
        "started_utc": started_at,
        "wall_seconds": round(wall, 2),
        "peak_tree_rss_gb": round(peak["tree_rss_kb"] / 1024**2, 3),
        "peak_system_increase_gb": round(peak["system_used_kb"] / 1024**2, 3),
        "max_single_process_rss_gb": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2, 3),
        "sample_interval_s": args.interval,
        "host": {
            "cpu_model": lscpu_model(),
            "logical_cpus": os.cpu_count(),
            "mem_total_gb": round(mem["MemTotal"] / 1024**2, 2),
            "kernel": platform.release(),
            "python": sys.version.split()[0],
        },
        "env": {k: os.environ.get(k) for k in
                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CONDA_DEFAULT_ENV")},
    }
    args.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec[k] for k in ("returncode", "wall_seconds", "peak_tree_rss_gb",
                                          "peak_system_increase_gb", "max_single_process_rss_gb")}))
    sys.exit(rc)


if __name__ == "__main__":
    main()
