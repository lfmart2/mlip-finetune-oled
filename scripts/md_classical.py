"""Run a classical protocol on a built box (env: md). Rerun the same command to resume.

    python scripts/md_classical.py --dir runs/md/toluene_n100_s1 --protocol liquid --ns 5 --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlipft import md_run as mr, md_systems as ms  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True, help="folder written by md_build.py")
    ap.add_argument("--protocol", choices=("liquid", "host", "gas", "relax"), required=True)
    ap.add_argument("--ns", type=float, default=5.0, help="production length in ns")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--dt-fs", type=float, default=2.0)
    ap.add_argument("--scale", type=float, default=1.0, help="shorten equilibration (smoke tests only)")
    a = ap.parse_args()
    top, _, pos, meta = ms.read_system(a.dir)
    xml = (a.dir / "system.xml").read_text()
    if meta["gas"] != (a.protocol == "gas"):
        ap.error("the gas protocol is for a --gas build, and only for it")
    stages = mr.protocol(a.protocol, a.ns, a.scale)
    recs = mr.run_protocol(stages, top, xml, pos, a.dir / "md", seed=a.seed, threads=a.threads,
                           dt_fs=a.dt_fs, log=lambda s: print(s, flush=True))
    f = a.dir / "md" / "classical_runs.json"
    old = json.loads(f.read_text()) if f.exists() else []
    old.append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "args": {k: str(v) for k, v in vars(a).items()}, "stages": recs,
                "openmm": ms.package_version("openmm"), "cpu_count": os.cpu_count(),
                "kernel": platform.release()})
    f.write_text(json.dumps(old, indent=2) + "\n")


if __name__ == "__main__":
    main()
