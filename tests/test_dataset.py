"""Tests of the label checks and of the set builder (no DFT is run; labels are made up)."""

import copy
import json

import numpy as np
import pytest
from ase import Atoms

from mlipft.dataset import build_split, cation_rule, check_record, dev_split, record_to_frames
from mlipft.dft_label import HARTREE_TO_EV, METHOD, STATES, cation_sampled


def geometry(mol_id="train_000", geom_id=0, order=0):
    at = Atoms("OH2", positions=[[0, 0, 0.12], [0, 0.76, -0.48], [0, -0.76, -0.48]])
    at.info.update(mol_id=mol_id, geom_id=geom_id, order=order, source="md", source_state="cation")
    return at


def record(geom):
    states = {}
    for i, (name, (q, m)) in enumerate(STATES.items()):
        checked = name == "triplet" or (name == "cation" and cation_sampled(geom.info["mol_id"], geom.info["geom_id"]))
        e = -76.0 + [0, 0.35, 0.15][i]
        states[name] = {"charge": q, "multiplicity": m, "energy_Eh": e, "energy_eV": e * HARTREE_TO_EV,
                        "forces_eV_per_A": [[0, 0, 1.0], [0, 0.5, -0.5], [0, -0.5, -0.5]],
                        "stability_checked": checked, "stability_rounds": [True] if checked else [],
                        "lowering_by_stability_meV": 0.0, "s2": 0.0, "s2_exact": 0.0}
    return {"mol_id": geom.info["mol_id"], "geom_id": geom.info["geom_id"], "status": "ok", "method": dict(METHOD),
            "symbols": geom.get_chemical_symbols(), "positions_A": geom.positions.tolist(), "states": states}


def test_good_record_passes():
    g = geometry()
    assert check_record(record(g), g) == ([], [])


@pytest.mark.parametrize("change, word", [
    (lambda r: r.update(status="quarantined", reason="x"), "quarantined"),
    (lambda r: r["method"].update(basis="def2-tzvp"), "method"),
    (lambda r: r["positions_A"][0].__setitem__(0, 0.01), "positions"),
    (lambda r: r.update(symbols=["S", "H", "H"]), "elements"),
    (lambda r: r["states"].pop("triplet"), "states present"),
    (lambda r: r["states"]["cation"].update(charge=0), "charge/multiplicity"),
    (lambda r: r["states"]["singlet"].update(energy_eV=-1.0), "disagree"),
    (lambda r: r["states"]["singlet"]["forces_eV_per_A"][0].__setitem__(2, 1.1), "net force"),
    (lambda r: r["states"]["singlet"]["forces_eV_per_A"][0].__setitem__(2, float("nan")), "not finite"),
    (lambda r: r["states"]["triplet"].update(stability_rounds=[False]), "unstable"),
    (lambda r: r["states"]["triplet"].update(stability_checked=False), "no stability check"),
])
def test_bad_records_are_rejected(change, word):
    g = geometry()
    r = record(g)
    change(r)
    assert any(word in e for e in check_record(r, g)[0])


def test_spin_contamination_is_flagged_not_rejected():
    g = geometry()
    r = record(g)
    r["states"]["cation"]["s2"] = 0.2
    errors, flags = check_record(r, g)
    assert not errors and "excess" in flags[0]


def test_frames_carry_labels_and_states():
    g = geometry()
    r = record(g)
    fr = record_to_frames(r, g)
    assert [(f.info["state"], f.info["total_charge"], f.info["total_spin"]) for f in fr] == \
        [("singlet", 0, 1), ("cation", 1, 2), ("triplet", 0, 3)]
    assert fr[1].info["REF_energy"] - fr[0].info["REF_energy"] == pytest.approx(0.35 * HARTREE_TO_EV)
    assert np.allclose(fr[2].arrays["REF_forces"], r["states"]["triplet"]["forces_eV_per_A"])


def test_build_split_accounts_for_every_geometry(tmp_path):
    geoms = [geometry(f"train_{i:03d}", 0, i) for i in range(4)]
    recs = [record(g) for g in geoms]
    recs[1]["states"]["singlet"]["energy_eV"] = 0.0
    for i in (0, 1, 3):     # geometry 2 has no file
        (tmp_path / f"train_{i:03d}_g0.json").write_text(json.dumps(recs[i]))
    frames, rep = build_split(geoms, tmp_path)
    assert rep["used"] == ["train_000_g0", "train_003_g0"] and len(frames) == 6
    assert rep["missing"] == ["train_002_g0"] and list(rep["quarantined"]) == ["train_001_g0"]
    (tmp_path / "stranger_g0.json").write_text(json.dumps(recs[0]))
    with pytest.raises(ValueError, match="not in the selection"):
        build_split(geoms, tmp_path)


def test_cation_rule():
    r = {"cations_unstable": [], "cations_unchecked": ["a"], "cations_checked": ["b"]}
    assert cation_rule({"train": r})["satisfied"]
    bad = copy.deepcopy(r) | {"cations_unstable": ["b"]}
    assert not cation_rule({"train": bad})["satisfied"]
    assert cation_rule({"train": bad | {"cations_unchecked": []}})["satisfied"]


def test_dev_split_shares_no_molecule_and_renumbers():
    frames = []
    for i in range(10):
        g = geometry(f"train_{i:03d}", 0, 100 + i)
        frames += record_to_frames(record(g), g)
    train, val = dev_split(frames)
    assert not {f.info["mol_id"] for f in train} & {f.info["mol_id"] for f in val}
    assert sorted({f.info["order"] for f in train}) == list(range(8)) and len(val) == 6
