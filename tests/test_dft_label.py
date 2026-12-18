"""Unit tests for mlipft/dft_label.py and scripts/run_dft_labels.py (small molecules only).

Run from the repo root:  OPENBLAS_NUM_THREADS=1 python -m pytest tests -q
Needs pyscf and pyscf-dispersion; skipped where PySCF is not installed (e.g. mace-cs env).
About a minute on 4 cores.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
pytest.importorskip("pyscf.dispersion")

from mlipft import dft_label as d  # noqa: E402

WATER = (["O", "H", "H"], np.array([[0.0, 0.0, 0.1], [0.0, 0.76, -0.45], [0.0, -0.78, -0.5]]))


@pytest.fixture(scope="module")
def water_singlet():
    return d.label_state(*WATER, "singlet")


def test_open_shell_guess_has_right_electron_counts(water_singlet):
    mol = d.build_molecule(*WATER, 1, 2)
    dm = d.open_shell_guess(water_singlet["_mo_coeff"], mol.nelectron, 2)
    s = mol.intor("int1e_ovlp")
    n_alpha, n_beta = (float(np.trace(dm[i] @ s)) for i in (0, 1))
    assert (round(n_alpha), round(n_beta)) == (5, 4)


def test_cation_sample_is_deterministic_and_about_20_percent():
    picks = [d.cation_sampled(f"train_{i:03d}", g) for i in range(500) for g in range(10)]
    assert 0.18 < np.mean(picks) < 0.22
    assert d.cation_sampled("train_007", 3) == d.cation_sampled("train_007", 3)


def test_forces_point_back_to_equilibrium_for_stretched_h2():
    rec = d.label_state(["H", "H"], np.array([[0, 0, 0.0], [0, 0, 1.0]]), "singlet")
    f = np.array(rec["forces_eV_per_A"])
    assert f[0, 2] > 0.5 and f[1, 2] < -0.5          # atoms pulled together (r_e ~ 0.75 A)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-3)  # no net force


def test_forces_match_finite_differences_for_water_triplet(water_singlet):
    mo = water_singlet["_mo_coeff"]
    f = np.array(d.label_state(*WATER, "triplet", mo)["forces_eV_per_A"])
    h, (a, k) = 1e-3, (1, 1)
    e = []
    for sign in (+1, -1):
        x = WATER[1].copy()
        x[a, k] += sign * h
        mol = d.build_molecule(WATER[0], x, 0, 3)
        mf, _ = d.converge(d.make_scf(mol, conv_tol=1e-11), d.open_shell_guess(mo, mol.nelectron, 3))
        e.append(mf.e_tot)
    f_fd = -(e[0] - e[1]) * d.HARTREE_TO_EV / (2 * h)
    assert abs(f[a, k] - f_fd) < 5e-3                 # 5 meV/A


def test_label_geometry_water_is_complete_and_physical():
    out = d.label_geometry(*WATER, mol_id="water", geom_id=0)
    assert out["status"] == "ok" and set(out["states"]) == {"singlet", "cation", "triplet"}
    e = {s: r["energy_eV"] for s, r in out["states"].items()}
    assert 10.0 < e["cation"] - e["singlet"] < 14.0    # vertical IE of water ~12.6 eV (exp.)
    assert out["states"]["triplet"]["stability_checked"] is True
    assert out["states"]["singlet"]["stability_checked"] is False
    assert abs(out["states"]["triplet"]["s2"] - 2.0) < 0.1
    assert out["states"]["singlet"]["dispersion_Eh"] < 0      # D3(BJ) is included
    assert all("_mo_coeff" not in r for r in out["states"].values())


def test_failure_is_quarantined_not_dropped(monkeypatch):
    real = d.label_state

    def failing(symbols, coords, state, *args, **kw):
        if state == "triplet":
            raise d.DFTFailure("SCF not converged after DIIS and Newton")
        return real(symbols, coords, state, *args, **kw)

    monkeypatch.setattr(d, "label_state", failing)
    out = d.label_geometry(*WATER, mol_id="water", geom_id=0)
    assert out["status"] == "quarantined" and "not converged" in out["reason"]
    assert set(out["states"]) == {"singlet", "cation"}


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_dft_labels.py"
    spec = importlib.util.spec_from_file_location("run_dft_labels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_orders_and_pilot_pick():
    from ase import Atoms

    m = _script()
    assert m.parse_orders("0-3") == [0, 1, 2, 3] and m.parse_orders("3,7") == [3, 7]
    by_split = {s: [Atoms("H" * n) for n in sizes] for s, sizes in
                {"train": [5, 9, 2], "val": [4], "test": [7], "heldout_scaffold": [3]}.items()}
    picked = [len(at) for _, at in m.pick_pilot(by_split)]
    assert picked == [2, 5, 9]


def test_forces_sum_to_zero_with_grid_response():
    """Translation invariance: with the grid response the net force vanishes."""
    rec = d.label_state(*WATER, "singlet")
    assert np.abs(np.array(rec["forces_eV_per_A"]).sum(axis=0)).max() < 1e-4   # 0.1 meV/A
