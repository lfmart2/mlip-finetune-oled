"""Tests for the fine-tuning speed pilot helpers (mlipft/ft_timing.py, scripts/time_command.py)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlipft import ft_timing as ft  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _selection(n=2):
    out = []
    for i in range(n):
        at = Atoms("CH4" if i == 0 else "H2O",
                   positions=np.random.default_rng(i).normal(size=(5 if i == 0 else 3, 3)))
        at.info.update(mol_id=f"train_{i:03d}", geom_id=10 + i)
        out.append(at)
    return out


def _p1(selection):
    recs = []
    for g in selection:
        for k, (state, q, m) in enumerate(ft.STATES):
            r = g.copy()
            r.info = {"mol_id": g.info["mol_id"], "geom_id": g.info["geom_id"], "state": state,
                      "REF_energy": -10.0 * len(g) + k, "total_charge": q, "total_spin": m}
            r.arrays["REF_forces"] = np.full((len(g), 3), 0.1 * (k + 1))
            recs.append(r)
    return recs[::-1]  # order must not matter


def test_labelled_frames_states_labels_and_order():
    sel = _selection()
    frames = ft.labelled_frames(sel, _p1(sel), n_geoms=2)
    assert len(frames) == 6
    assert [f.info["state"] for f in frames[:3]] == ["singlet", "cation", "triplet"]
    for f, (state, q, m) in zip(frames[:3], ft.STATES):
        assert (f.info["total_charge"], f.info["total_spin"]) == (q, m)
        assert (f.info["charge"], f.info["spin"]) == (q, m)
    # labels come from the matching state record, not from another state
    assert frames[1].info["REF_energy"] == pytest.approx(-50.0 + 1)
    assert np.allclose(frames[2].arrays["REF_forces"], 0.3)
    assert np.allclose(frames[0].positions, sel[0].positions)


def test_labelled_frames_takes_prefix_only():
    sel = _selection()
    frames = ft.labelled_frames(sel, _p1(sel), n_geoms=1)
    assert {f.info["mol_id"] for f in frames} == {"train_000"}


def test_labelled_frames_rejects_missing_state():
    sel = _selection()
    p1 = [r for r in _p1(sel) if not (r.info["mol_id"] == "train_000" and r.info["state"] == "cation")]
    with pytest.raises(KeyError):
        ft.labelled_frames(sel, p1, n_geoms=2)


def test_labelled_frames_rejects_moved_coordinates():
    sel = _selection()
    p1 = _p1(sel)
    p1[0].positions[0, 0] += 1e-3
    with pytest.raises(ValueError, match="differs"):
        ft.labelled_frames(sel, p1, n_geoms=2)


def test_labelled_frames_rejects_duplicate_record():
    sel = _selection()
    p1 = _p1(sel)
    with pytest.raises(ValueError, match="duplicate"):
        ft.labelled_frames(sel, p1 + [p1[0]], n_geoms=2)


def test_written_files_round_trip(tmp_path):
    sel = _selection()
    frames = ft.labelled_frames(sel, _p1(sel), n_geoms=2)
    ft.write_mace_xyz(frames, tmp_path / "mace" / "train.xyz")
    back = read(tmp_path / "mace" / "train.xyz", index=":")
    assert len(back) == 6
    assert back[1].info["total_charge"] == 1 and back[1].info["total_spin"] == 2
    assert back[1].info["REF_energy"] == pytest.approx(frames[1].info["REF_energy"])
    assert np.allclose(back[2].arrays["REF_forces"], frames[2].arrays["REF_forces"])

    ft.write_uma_files(frames, tmp_path / "uma")
    files = sorted((tmp_path / "uma").glob("*.extxyz"))
    assert len(files) == 6
    u = read(files[1])
    assert u.info["charge"] == 1 and u.info["spin"] == 2
    assert u.get_potential_energy() == pytest.approx(frames[1].info["REF_energy"])
    assert np.allclose(u.get_forces(), frames[1].arrays["REF_forces"])


def test_mace_step_times(tmp_path):
    lines = [
        {"mode": "eval", "epoch": None, "loss": 1.0, "time": 50.0},
        {"mode": "opt", "epoch": 0, "loss": 1.0, "time": 2.0},
        {"mode": "opt", "epoch": 0, "loss": 1.0, "time": 3.0},
        {"mode": "eval", "epoch": 0, "loss": 1.0, "time": 9.0},
        {"mode": "opt", "epoch": 1, "loss": 1.0, "time": 7.0},
    ]
    p = tmp_path / "x_train.txt"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert ft.mace_step_times(p, epoch=0) == [2.0, 3.0]
    assert ft.mace_step_times(p) == [2.0, 3.0, 7.0]


def test_uma_step_times():
    log = (
        "INFO:root:something else\n"
        "2026-12-18 INFO {'train/loss': 1.2, 'train/lr': 0.0004, 'train/step': 0, 'train/epoch': 0.0, "
        "'train/samples_per_second(approx)': 0.5, 'train/atoms_per_second(approx)': 15.0, "
        "'train/num_atoms_on_rank': 60, 'train/num_samples_on_rank': 2, 'train/grad_norm': 3.0}\n"
        "2026-12-18 INFO {'train/loss': 1.1, 'train/lr': 0.0004, 'train/step': 1, 'train/epoch': 0.1, "
        "'train/samples_per_second(approx)': 1.0, 'train/atoms_per_second(approx)': 30.0, "
        "'train/num_atoms_on_rank': 60, 'train/num_samples_on_rank': 2}\n"
    )
    assert ft.uma_step_times(log) == pytest.approx([4.0, 2.0])


def test_extrapolate_epoch_and_gate():
    ext = ft.extrapolate_epoch(100.0, n_trained=10, pilot_atoms=[10] * 10, full_atoms=[20] * 100)
    assert ext["seconds_per_structure"] == pytest.approx(10.0)
    assert ext["epoch_seconds_per_structure_scaling"] == pytest.approx(1000.0)
    assert ext["epoch_seconds_per_atom_scaling"] == pytest.approx(2000.0)  # larger molecules
    assert ext["epoch_hours_conservative"] == pytest.approx(2000.0 / 3600)
    # last incomplete batch dropped: 8 of 10 structures trained in the same time
    ext8 = ft.extrapolate_epoch(80.0, n_trained=8, pilot_atoms=[10] * 10, full_atoms=[10] * 100)
    assert ext8["seconds_per_structure"] == pytest.approx(10.0)
    assert ext8["epoch_seconds_per_atom_scaling"] == pytest.approx(1000.0)
    with pytest.raises(ValueError):
        ft.extrapolate_epoch(1.0, n_trained=11, pilot_atoms=[10] * 10, full_atoms=[10] * 100)
    assert ft.gate_verdict(1.0, 6.0)["pass"]          # limits are inclusive
    assert not ft.gate_verdict(1.01, 2.0)["pass"]
    assert ft.gate_verdict(0.5, 12.0, limit_gb=15.0)["pass"]   # GPU limit (row 16)
    v = ft.gate_verdict(0.5, 6.5)
    assert v["time_ok"] and not v["ram_ok"] and not v["pass"]


def test_time_command_measures_wall_and_memory(tmp_path):
    out = tmp_path / "t.json"
    code = "import time; b = bytearray(300 * 1024**2); b[::4096] = b'x' * len(b[::4096]); time.sleep(1.5)"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "time_command.py"), "--out", str(out),
                    "--interval", "0.1", "--", sys.executable, "-c", code], check=True)
    rec = json.loads(out.read_text())
    assert rec["returncode"] == 0
    assert 1.4 < rec["wall_seconds"] < 10
    assert 0.25 < rec["peak_tree_rss_gb"] < 1.0      # 300 MiB = 0.29 GiB touched
    assert 0.25 < rec["max_single_process_rss_gb"] < 1.0


def test_time_command_counts_child_processes(tmp_path):
    out = tmp_path / "t.json"
    child = "import time; b = bytearray(200 * 1024**2); b[::4096] = b'x' * len(b[::4096]); time.sleep(1.5)"
    parent = (f"import subprocess, sys; ps = [subprocess.Popen([sys.executable, '-c', {child!r}]) "
              "for _ in range(2)]; [p.wait() for p in ps]")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "time_command.py"), "--out", str(out),
                    "--interval", "0.1", "--", sys.executable, "-c", parent], check=True)
    rec = json.loads(out.read_text())
    assert rec["peak_tree_rss_gb"] > 0.35            # two children of ~0.2 GiB each, summed


def test_time_command_passes_failure_through(tmp_path):
    out = tmp_path / "t.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "time_command.py"), "--out", str(out),
                        "--", sys.executable, "-c", "raise SystemExit(3)"])
    assert r.returncode == 3
    assert json.loads(out.read_text())["returncode"] == 3


def test_time_command_kills_run_over_limit(tmp_path):
    out, tl = tmp_path / "t.json", tmp_path / "mem.csv"
    code = "import time; b = bytearray(400 * 1024**2); b[::4096] = b'x' * len(b[::4096]); time.sleep(20)"
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "time_command.py"), "--out", str(out),
                        "--interval", "0.1", "--timeline", str(tl), "--max-gb", "0.2", "--",
                        sys.executable, "-c", code])
    assert time.perf_counter() - t0 < 10          # killed long before the 20 s sleep ends
    rec = json.loads(out.read_text())
    assert rec["killed_over_max_gb"] is True and rec["returncode"] != 0 and r.returncode != 0
    lines = tl.read_text().splitlines()
    assert lines[0] == "seconds,tree_rss_gb,system_available_gb" and len(lines) > 2


def test_time_command_samples_gpu_memory_with_fake_nvidia_smi(tmp_path):
    fake = tmp_path / "bin" / "nvidia-smi"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\ncase \"$*\" in *name*) echo 'Tesla T4, 15360 MiB';; *) echo 2048;; esac\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}"}
    out, tl = tmp_path / "t.json", tmp_path / "mem.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "time_command.py"), "--out", str(out),
                    "--interval", "0.1", "--timeline", str(tl), "--gpu", "--",
                    sys.executable, "-c", "import time; time.sleep(0.5)"], check=True, env=env)
    rec = json.loads(out.read_text())
    assert rec["peak_gpu_used_gb"] == pytest.approx(2.0)
    assert rec["gpu"].startswith("Tesla T4")
    assert tl.read_text().splitlines()[0].endswith(",gpu_used_gb")
