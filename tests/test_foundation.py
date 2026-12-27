"""Tests of the two-step zero-shot scoring, with a made-up calculator instead of UMA."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write

from test_training import molecules

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import predict_foundation  # noqa: E402
import score_foundation  # noqa: E402

SHIFT = {1: -0.3, 6: 1.1, 7: 0.4, 8: -2.0, 9: 0.7, 16: 5.0}


class Fake(Calculator):
    """Label plus a per-element shift; charge and spin read from atoms.info, as UMA does."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, frames, stale=False):
        super().__init__()
        self.table = {(f.positions.tobytes(), f.info["charge"], f.info["spin"]): f for f in frames}
        self.stale, self.calls = stale, 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        f = self.table[(atoms.positions.tobytes(), atoms.info["charge"], atoms.info["spin"])]
        self.calls += 1
        e = f.info["REF_energy"] + sum(SHIFT[z] for z in f.numbers) + (self.calls if self.stale else 0)
        self.results = {"energy": e, "forces": f.arrays["REF_forces"] + 0.02}


def save(folder, split, frames, calc):
    write(folder / f"{split}.xyz", frames, format="extxyz")
    frames = read(folder / f"{split}.xyz", index=":")
    calc.table = Fake(frames).table
    e, f = predict_foundation.predict_all(calc, frames)
    np.savez(folder / f"{split}.npz", energies=e, forces=f, n_atoms=[len(a) for a in frames],
             keys=[f"{a.info['mol_id']}_g{a.info['geom_id']}_{a.info['state']}" for a in frames])
    sha = hashlib.sha256((folder / f"{split}.xyz").read_bytes()).hexdigest()
    (folder / f"{split}.json").write_text(json.dumps({"data_sha256": sha, "model": "fake", "versions": {}}))


def test_offset_is_removed_and_forces_are_scored(tmp_path, monkeypatch):
    frames = molecules(6)
    for split, part in (("train", frames[:12]), ("val", frames[12:])):
        save(tmp_path, split, part, Fake(part))
    monkeypatch.setattr(sys, "argv", ["x", "--data", str(tmp_path), "--pred", str(tmp_path),
                                      "--out", str(tmp_path / "ft"), "--n_geoms", "4"])
    score_foundation.main()
    r = json.loads((tmp_path / "ft/uma_zeroshot_n4_s0/eval_val.json").read_text())["sets"]["val"]
    assert r["errors"]["all"]["E_mae_meV_per_atom"] < 1e-3      # per-element shift fully refitted
    assert r["errors"]["all"]["F_mae_meV_A"] == pytest.approx(20, abs=1e-3)
    assert r["gaps_all"]["IE"]["mae_meV"] < 1e-3


def test_changed_labels_are_refused(tmp_path):
    frames = molecules(2)
    save(tmp_path, "val", frames, Fake(frames))
    frames[0].info["REF_energy"] += 1
    write(tmp_path / "val.xyz", frames, format="extxyz")
    with pytest.raises(ValueError, match="another version"):
        score_foundation.load("val", tmp_path, tmp_path)


def test_irreproducible_energy_is_an_error():
    frames = molecules(1)
    with pytest.raises(RuntimeError, match="repeated"):
        predict_foundation.predict_all(Fake(frames, stale=True), frames)
