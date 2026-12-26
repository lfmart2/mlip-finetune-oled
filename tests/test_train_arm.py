"""Command-line test: a run of train_arm.py that is killed continues to the end when the same
command is repeated, refuses other settings, and can be scored (about 1 min)."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from ase.io import write

from test_training import molecules

ROOT = Path(__file__).resolve().parents[1]


def test_kill_continue_and_score(tmp_path):
    frames = molecules(6)
    (tmp_path / "data").mkdir()
    write(tmp_path / "data/train.xyz", frames[:12], format="extxyz")
    write(tmp_path / "data/val.xyz", frames[12:], format="extxyz")
    cmd = [sys.executable, "scripts/train_arm.py", "--arm", "scratch", "--n_geoms", "4", "--data", str(tmp_path / "data"),
           "--out", str(tmp_path / "ft"), "--max_steps", "60", "--stage_one_max", "40", "--eval_every", "10"]
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    run = tmp_path / "ft/scratch_n4_s0"
    first = subprocess.Popen(cmd, cwd=ROOT, env=env)
    for _ in range(600):
        if (run / "last.pt").exists():
            break
        time.sleep(0.1)
    first.send_signal(signal.SIGKILL)
    first.wait()
    if (run / "result.json").exists():
        pytest.skip("run finished before it could be killed")
    other = subprocess.run([*cmd, "--lr", "0.5"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert other.returncode != 0 and "protocol" in other.stderr
    again = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    assert again.returncode == 0 and "continuing" in again.stdout, again.stderr
    assert json.loads((run / "result.json").read_text())["steps"] == 60 and not (run / "last.pt").exists()
    steps = [(r["stage"], r["step"]) for r in map(json.loads, (run / "log.jsonl").read_text().splitlines())]
    assert steps == sorted(set(steps))
    scored = subprocess.run([sys.executable, "scripts/evaluate_arm.py", str(run), "--data", str(tmp_path / "data"), "--export"],
                            cwd=ROOT, env=env, capture_output=True, text=True)
    out = json.loads((run / "eval_val.json").read_text())
    assert out["checks"]["ase_export"]["pass"] and out["checks"]["forces"]["pass"], scored.stdout
