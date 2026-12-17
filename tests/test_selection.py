"""Unit tests for mlipft/selection.py. Run from the repo root:  python -m pytest tests -q

The tests build small fake "Project 1" records (ASE Atoms with the same info keys as the
real split files), so they need no data from the laptop.
"""

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation

from mlipft.selection import (
    distance_vector,
    fps_order,
    group_geometries,
    round_robin,
    select_split,
)

STATES = ("singlet", "cation", "triplet")


def fake_records(mol_id, n_geoms, rng, n_atoms=5, drop=None):
    """n_geoms geometries x 3 states; geometry 0 is the singlet minimum. `drop` removes
    one (geom_id, state) record to imitate a quarantined label."""
    base = rng.normal(size=(n_atoms, 3)) * 1.5
    out = []
    for gid in range(n_geoms):
        pos = base + (0 if gid == 0 else rng.normal(scale=0.1 * gid, size=base.shape))
        source, sstate = ("min", "singlet") if gid == 0 else ("md", "cation")
        for s in STATES:
            if drop == (gid, s):
                continue
            at = Atoms("C" * n_atoms, positions=pos)
            at.info.update(mol_id=mol_id, geom_id=gid, state=s, source=source,
                           source_state=sstate, smiles="C", hash=f"{mol_id}-{gid}-{s}")
            out.append(at)
    return out


def test_distance_vector_ignores_rotation_and_translation():
    rng = np.random.default_rng(1)
    pos = rng.normal(size=(6, 3))
    moved = Rotation.random(random_state=2).apply(pos) + np.array([3.0, -1.0, 7.0])
    assert np.allclose(distance_vector(pos), distance_vector(moved), atol=1e-12)
    assert len(distance_vector(pos)) == 6 * 5 // 2


def test_fps_picks_the_farthest_point_next():
    vecs = np.array([[0.0], [1.0], [10.0], [4.0]])
    # from 0: farthest is 10 (row 2); then the point farthest from {0, 10} is 4 (row 3)
    assert fps_order(vecs, first=0) == [0, 2, 3, 1]


def test_fps_returns_every_row_once():
    vecs = np.random.default_rng(3).normal(size=(12, 4))
    order = fps_order(vecs, first=5)
    assert order[0] == 5 and sorted(order) == list(range(12))


def test_round_robin_takes_one_per_molecule_per_round_and_is_nested():
    per = {"a": ["a0", "a1", "a2"], "b": ["b0"], "c": ["c0", "c1"]}
    full = round_robin(per, 6, np.random.default_rng(0))
    assert set(full[:3]) == {"a0", "b0", "c0"}          # round 1: first of each molecule
    assert sorted(full) == sorted(sum(per.values(), []))
    for k in range(1, 6):                               # same seed, fewer items = prefix
        assert round_robin(per, k, np.random.default_rng(0)) == full[:k]
    with pytest.raises(ValueError):
        round_robin(per, 7, np.random.default_rng(0))


def test_group_geometries_excludes_incomplete_geometries():
    rng = np.random.default_rng(4)
    frames = fake_records("m0", 3, rng, drop=(1, "triplet"))
    geoms, excluded = group_geometries(frames)
    assert sorted(geoms) == [("m0", 0), ("m0", 2)]
    assert excluded == [{"mol_id": "m0", "geom_id": 1, "reason": "states ['cation', 'singlet']"}]


def test_group_geometries_excludes_mismatched_coordinates():
    rng = np.random.default_rng(5)
    frames = fake_records("m0", 2, rng)
    frames[1].positions[0, 0] += 0.01   # the cation record of geometry 0 moved
    geoms, excluded = group_geometries(frames)
    assert ("m0", 0) not in geoms and excluded[0]["reason"].startswith("state records differ")


def test_select_split_min_start_includes_every_minimum_first():
    rng = np.random.default_rng(6)
    frames = sum((fake_records(f"m{i}", 4, rng) for i in range(5)), [])
    geoms, _ = group_geometries(frames)
    chosen = select_split(geoms, 12, start="min", seed=0)
    first_round = chosen[:5]
    assert all(g["source"] == "min" for g in first_round)
    assert len({g["mol_id"] for g in first_round}) == 5
    assert [g["order"] for g in chosen] == list(range(12))


def test_select_split_is_deterministic_and_nested():
    rng = np.random.default_rng(7)
    frames = sum((fake_records(f"m{i}", 5, rng) for i in range(6)), [])
    keys = lambda gs: [(g["mol_id"], g["geom_id"]) for g in gs]  # noqa: E731
    g1, _ = group_geometries(frames)
    g2, _ = group_geometries(frames)
    full = keys(select_split(g1, 20, start="random", seed=0))
    assert keys(select_split(g2, 20, start="random", seed=0)) == full
    g3, _ = group_geometries(frames)
    assert keys(select_split(g3, 9, start="random", seed=0)) == full[:9]


def test_select_split_rejects_bad_start():
    geoms, _ = group_geometries(fake_records("m0", 2, np.random.default_rng(8)))
    with pytest.raises(ValueError):
        select_split(geoms, 1, start="middle", seed=0)
