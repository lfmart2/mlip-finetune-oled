"""Run one command and record its wall time and peak memory (Step 4 speed pilot).

Usage (repo root):
    python scripts/time_command.py --out runs/ft_timing/omol_f64/time.json -- <command ...>

Memory is sampled every 0.5 s in two ways:
  tree_rss   sum of VmRSS over the command and all its child processes (/proc/<pid>/status);
             this is the number compared with the 6 GB gate
  system     MemTotal - MemAvailable of the whole WSL VM (/proc/meminfo), minus its value
             just before the start; a cross-check that also sees page cache and other load
With --timeline, every sample is also written to a CSV (flushed at once, so it survives a
crash), to see which phase (model loading, training steps, final evaluation, saving) sets
the peak. With --gpu, GPU memory in use (nvidia-smi, whole GPU 0) is sampled too.
With --max-gb, the command is killed as soon as its tree RSS exceeds the limit,
and the JSON says so: a run over the gate then fails cleanly instead of freezing the laptop.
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
import signal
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


def gpu_used_mb() -> float | None:
    """Memory in use on GPU 0 in MB from nvidia-smi (whole GPU, CUDA context included),
    or None if there is no nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return float(out.stdout.split()[0]) if out.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def gpu_name() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 else None
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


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
                    help="optional CSV of (seconds since start, tree RSS GB, system available GB), "
                         "written and flushed at every sample so it survives a crash")
    ap.add_argument("--max-gb", type=float, default=None,
                    help="kill the command (and its children) as soon as the tree RSS exceeds this, "
                         "so a run over the gate fails cleanly instead of swapping the machine to a halt")
    ap.add_argument("--gpu", action="store_true",
                    help="also sample GPU memory in use (nvidia-smi) and record its peak")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("no command given after --")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    base_used = used_kb()
    peak = {"tree_rss_kb": 0, "system_used_kb": 0, "gpu_mb": None}
    start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    proc = subprocess.Popen(cmd)
    stop = threading.Event()
    killed = {"over_limit": False}
    tl = None
    if args.timeline is not None:
        args.timeline.parent.mkdir(parents=True, exist_ok=True)
        tl = open(args.timeline, "w", buffering=1)  # line-buffered: each sample reaches the disk
        tl.write("seconds,tree_rss_gb,system_available_gb" + (",gpu_used_gb" if args.gpu else "") + "\n")

    def sample():
        while not stop.is_set():
            pids = tree_pids(proc.pid, children_map())
            rss = sum(vmrss_kb(p) for p in pids)
            avail = read_meminfo_kb(Path("/proc/meminfo").read_text())["MemAvailable"]
            gpu = gpu_used_mb() if args.gpu else None
            if gpu is not None:
                peak["gpu_mb"] = max(peak["gpu_mb"] or 0.0, gpu)
            if tl is not None:
                extra = (f",{gpu / 1024:.3f}" if gpu is not None else ",") if args.gpu else ""
                tl.write(f"{time.perf_counter() - start:.1f},{rss / 1024**2:.3f},{avail / 1024**2:.3f}{extra}\n")
                os.fsync(tl.fileno())
            peak["tree_rss_kb"] = max(peak["tree_rss_kb"], rss)
            if args.max_gb is not None and rss / 1024**2 > args.max_gb and not killed["over_limit"]:
                killed["over_limit"] = True
                for p in reversed(pids):            # children first, then the command itself
                    try:
                        os.kill(p, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            peak["system_used_kb"] = max(peak["system_used_kb"], used_kb() - base_used)
            stop.wait(args.interval)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    rc = proc.wait()
    wall = time.perf_counter() - start
    stop.set()
    t.join()

    if tl is not None:
        tl.close()
    mem = read_meminfo_kb(Path("/proc/meminfo").read_text())
    rec = {
        "command": cmd,
        "returncode": rc,
        "killed_over_max_gb": killed["over_limit"],
        "max_gb": args.max_gb,
        "started_utc": started_at,
        "wall_seconds": round(wall, 2),
        "peak_tree_rss_gb": round(peak["tree_rss_kb"] / 1024**2, 3),
        "peak_system_increase_gb": round(peak["system_used_kb"] / 1024**2, 3),
        "max_single_process_rss_gb": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2, 3),
        "peak_gpu_used_gb": None if peak["gpu_mb"] is None else round(peak["gpu_mb"] / 1024, 3),
        "gpu": gpu_name() if args.gpu else None,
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
                                          "peak_system_increase_gb", "max_single_process_rss_gb",
                                          "peak_gpu_used_gb")}))
    sys.exit(rc)


if __name__ == "__main__":
    main()
