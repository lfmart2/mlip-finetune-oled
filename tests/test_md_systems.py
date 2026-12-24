"""Tests for box building, the classical protocols and the MLIP timing helpers.
Parts that need OpenFF, Packmol or OpenMM are skipped where those are not installed."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlipft import md_mlip as ml, md_run as mr, md_systems as ms  # noqa: E402


def test_box_edge_gives_the_density():
    L = ms.box_edge_nm(100, 92.14, 0.8622)
    assert 100 * 92.14 / 6.02214076e23 / (L * 1e-7) ** 3 == pytest.approx(0.8622)


def test_protocols():
    host = mr.protocol("host", 5.0)
    assert sum(s.ns for s in host if s.production) == pytest.approx(5.0)
    cool = next(s for s in host if s.name == "cool")
    assert (cool.t_start, cool.t_end) == (600.0, 300.0)
    assert all(s.t_start == 300.0 and s.npt for s in host if s.production)
    assert not any(s.npt for s in mr.protocol("gas", 1.0))
    with pytest.raises(ValueError):
        mr.protocol("plasma", 1.0)


def test_ramp():
    t = mr.ramp_temperatures(600, 300, 60)
    assert len(t) == 60 and t[-1] == 300 and t[0] == 595


def test_speed_arithmetic():
    assert ml.ps_per_day(8.64, 1.0) == pytest.approx(10.0)
    s = ml.steady_step_time([50, 40, 30] + [2.0] * 9 + [9.0])
    assert s["median_s"] == 2.0 and s["n_timed"] == 10
    with pytest.raises(ValueError):
        ml.steady_step_time([1, 1, 1, 1])


@pytest.mark.skipif(shutil.which("packmol") is None, reason="needs packmol")
def test_pack_box_no_contacts_and_seeds_differ():
    h2 = np.array([[0.0, 0, 0], [0.074, 0, 0]])
    a = ms.pack_box(["H", "H"], h2, 50, 1.8, seed=1)
    b = ms.pack_box(["H", "H"], h2, 50, 1.8, seed=2)
    assert a.shape == (100, 3) and not np.allclose(a, b)
    d = a[:, None] - a[None]
    d -= 1.8 * np.round(d / 1.8)                      # includes contacts through the faces
    r = np.linalg.norm(d, axis=-1)
    mol = np.arange(100) // 2
    assert r[mol[:, None] != mol[None]].min() > 0.19


@pytest.fixture(scope="module")
def toluene8():
    pytest.importorskip("openff.toolkit")
    mol = ms.make_molecule("Cc1ccccc1")
    xyz = mol.conformers[0].m_as("nanometer")
    L = ms.box_edge_nm(8, 92.14, 0.5)
    pos = ms.pack_box([a.symbol for a in mol.atoms], xyz, 8, L, 1)
    return (mol, pos, L, *ms.parametrise(mol, 8, pos, L, cutoff_nm=0.6))


def test_system_physics(toluene8):
    import openmm as mm
    mol, pos, L, top, system = toluene8
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    q = [nb.getParticleParameters(i)[0]._value for i in range(system.getNumParticles())]
    assert abs(sum(q)) < 1e-3                          # neutral box
    assert nb.getNonbondedMethod() == mm.NonbondedForce.PME
    assert nb.getUseDispersionCorrection()             # matters for density
    assert system.getNumConstraints() == 8 * 8         # every C-H bond, nothing else


def test_classical_forces_are_the_gradient(toluene8):
    _, pos, L, top, system = toluene8
    ctx = ml.context_for(system, pos, np.eye(3) * L)
    f = ml.energy_forces(ctx)[1]
    assert ml.directional_force_error(ctx, pos, h_nm=1e-4) < 0.01 * np.abs(f).max() / ml.EV_KJ / 10 * 1000


def test_write_read_and_tamper(toluene8, tmp_path):
    _, pos, L, top, system = toluene8
    ms.write_system(tmp_path / "b", top, system, pos, {"gas": False})
    _, s2, p2, meta = ms.read_system(tmp_path / "b")
    assert s2.getNumParticles() == 120 == meta["n_atoms"] and np.allclose(p2, pos)
    f = tmp_path / "b" / "system.xml"
    f.write_text(f.read_text() + " ")
    with pytest.raises(ValueError):
        ms.read_system(tmp_path / "b")


def test_run_resumes_and_uses_new_noise(toluene8, tmp_path):
    import openmm as mm
    _, pos, L, top, system = toluene8
    xml = mm.XmlSerializer.serialize(system)
    st = [mr.Stage("a", False, 298.15, 298.15, 2e-4), mr.Stage("b", False, 298.15, 298.15, 2e-4)]
    logs = []
    assert len(mr.run_protocol(st, top, xml, pos, tmp_path, log=logs.append, report_ps=0.02)) == 2
    (tmp_path / "b.state.xml").unlink()                # as if interrupted during b
    logs.clear()
    recs = mr.run_protocol(st, top, xml, pos, tmp_path, log=logs.append, report_ps=0.02)
    assert [r["name"] for r in recs] == ["b"] and "skipped" in logs[0]


def test_one_md_step_costs_one_force_evaluation():
    """The timing counts one model evaluation per step; reading the energy costs another."""
    mm = pytest.importorskip("openmm")
    calls = []

    def fake_model(state):
        calls.append(1)
        return 0.0, np.zeros((2, 3))

    system = mm.System()
    system.addParticle(1.0)
    system.addParticle(1.0)
    system.addForce(mm.PythonForce(fake_model))
    ctx = ml.context_for(system, np.array([[0.0, 0, 0], [1, 0, 0]]))
    ctx.getIntegrator().step(3)                        # first call may evaluate at the start
    n0 = len(calls)
    for _ in range(10):
        ctx.getIntegrator().step(1)
    assert len(calls) - n0 == 10
    ctx.getState(energy=True)
    assert len(calls) - n0 == 11
