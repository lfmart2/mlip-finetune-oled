"""Tests for mlipft/md_analysis.py against cases with known answers (any env with pymbar)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlipft import md_analysis as an  # noqa: E402

TOLUENE_BONDS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1),
                 (0, 7), (0, 8), (0, 9), (2, 10), (3, 11), (4, 12), (5, 13), (6, 14)]


def ar1(n, phi, rng):
    """Correlated noise with unit variance and statistical inefficiency (1+phi)/(1-phi)."""
    x = np.zeros(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
    return x


def test_equilibration_finds_the_drift():
    pytest.importorskip("pymbar")
    rng = np.random.default_rng(0)
    x = ar1(4000, 0.5, rng)
    x[:500] += np.linspace(30, 0, 500)          # decaying start
    t0 = an.equilibrated(x)["t0"]
    assert 350 <= t0 <= 900


def test_error_bar_covers_the_true_error_of_correlated_data():
    pytest.importorskip("pymbar")
    rng = np.random.default_rng(1)
    phi, n = 0.8, 4000
    s = an.summarise(ar1(n, phi, rng))
    exact = np.sqrt((1 + phi) / (1 - phi) / n)
    assert 0.6 * exact < s["err"] < 2.5 * exact
    assert abs(s["mean"]) < 4 * exact


def test_block_sem_white_noise():
    x = np.random.default_rng(2).normal(size=100_000)
    assert an.block_sem(x, 20) == pytest.approx(1 / np.sqrt(1e5), rel=0.5)
    with pytest.raises(ValueError):
        an.block_sem(np.ones(3), 5)


def test_boxes():
    assert an.boxes_agree([1.0, 1.01, 0.99], [0.01] * 3)
    assert not an.boxes_agree([1.0, 1.1], [0.01] * 2)
    m, e = an.combine_boxes([1.0, 1.2], [0.01, 0.01])
    assert m == pytest.approx(1.1) and e == pytest.approx(0.1)      # spread dominates


def test_heat_of_vaporisation_and_experiment():
    # 10 molecules, each 35 kJ/mol more stable in the liquid: 35 + RT
    assert an.heat_of_vaporisation(50.0, 150.0, 10, 298.15) == pytest.approx(35 + 2.479, abs=1e-3)
    assert an.majer_svoboda_toluene(298.15) == pytest.approx(38.0, abs=0.1)


def test_toluene_ring_atoms():
    assert an.strip_chains(15, TOLUENE_BONDS) == [1, 2, 3, 4, 5, 6]


def test_aryl_n_torsion_ignores_ring_bonds():
    # N in a 3-ring (atoms 0 1 2) carrying one aryl-like C3 ring (3 4 5): only N0-C3 rotates
    bonds = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5), (5, 3)]
    assert an.aryl_n_torsions(["N", "C", "C", "C", "C", "C"], bonds) == [(1, 0, 3, 4)]


def test_dihedral_and_fold():
    p = [np.array(v, float) for v in ((1, 0, 0), (0, 0, 0), (0, 0, 1))]
    for deg in (0, 40, 90, 170, -60):
        a = np.radians(deg)
        q = np.array([np.cos(a), np.sin(a), 1.0])
        assert abs(an.dihedral_deg(*p, q)) == pytest.approx(abs(deg), abs=1e-9)
    assert an.fold_to_90(np.array([0, 180, -170, 100, 90])) == pytest.approx([0, 0, 10, 80, 90])


def test_rdf_of_ideal_gas_is_one():
    rng = np.random.default_rng(3)
    L = 2.0
    r, g = an.rdf(rng.uniform(0, L, size=(400, 60, 3)), np.full(400, L), 1.0, 20)
    assert g[4:] == pytest.approx(1.0, abs=0.05)


def test_rdf_minimum_image_and_range():
    p = np.array([[[0.05, 0, 0], [1.95, 0, 0]]])     # 0.1 apart across the boundary
    r, g = an.rdf(p, np.array([2.0]), 1.0, 10)
    assert r[np.argmax(g)] == pytest.approx(0.15) or r[np.argmax(g)] == pytest.approx(0.05)
    with pytest.raises(ValueError):
        an.rdf(p, np.array([2.0]), 1.2)
