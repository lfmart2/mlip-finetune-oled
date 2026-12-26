"""Tests of offsets, networks, training loop and scores, on a tiny network (about 1 min).

MACE-OMOL-0 itself (422 MB) is tested by scripts/evaluate_arm.py on every run.
Set P1_REPO=~/mace-cs to compare the Built-in network with the Project 1 code as well."""

import json
import os
import sys
from pathlib import Path

import mace  # noqa: F401
import numpy as np
import pytest
import torch
from ase import Atoms

from mlipft import arms
from mlipft.evaluation import ase_check, gap_errors, physical_checks, state_errors
from mlipft.training import EMA, Protocol, Trainer, batch_indices, loss_sums, split_batch

TINY = {**arms.BUILTIN, "channels": 8, "max_L": 0, "radial_MLP": [16]}
STATES = (("singlet", 0, 1), ("cation", 1, 2), ("triplet", 0, 3))


def molecules(n=6, seed=0):
    """n random small molecules x 3 states with smooth, consistent made-up labels: a harmonic
    pair energy whose stiffness depends on the state, plus element and state constants."""
    rng = np.random.default_rng(seed)
    frames = []
    for g in range(n):
        numbers = [6, 7, 8, 1, 1] if g % 2 else [6, 9, 16, 1]
        base = np.array([[0, 0, 0], [1.3, 0, 0], [0, 1.4, 0], [0, 0, 1.1], [-1.0, -0.5, 0]])[:len(numbers)]
        pos = base + rng.normal(0, 0.08, base.shape)
        for i, (state, q, m) in enumerate(STATES):
            k, d = 1.0 + 0.3 * i, pos[:, None] - pos[None]
            r = np.linalg.norm(d, axis=-1) + np.eye(len(pos))
            off = 1 - np.eye(len(pos))
            e = 0.25 * k * ((r - 1.5) ** 2 * off).sum()
            f = -(k * ((r - 1.5) / r * off)[..., None] * d).sum(1)
            at = Atoms(numbers, positions=pos)
            at.info.update(mol_id=f"m{g}", geom_id=0, order=g, source="min" if g < 2 else "md",
                           source_state="singlet", state=state, total_charge=q, total_spin=m, charge=q, spin=m,
                           REF_energy=float(e - 1000.0 * sum(numbers) + (0, 8.0, 3.0)[i]))
            at.arrays["REF_forces"] = f
            frames.append(at)
    return frames


def tiny_potential(frames, seed=0):
    torch.manual_seed(seed)
    net = arms.builtin_network(4.0, 1.0, 0.0, cfg=TINY)
    return arms.Potential(net, arms.fit_offset(frames, [f.info["REF_energy"] for f in frames]))


# ---- offsets
def test_offset_recovers_known_values():
    frames = molecules(6)
    # compositions of `molecules` do not fix six element energies, so check the prediction
    counts = arms.element_counts(frames)
    e = np.array([-16.0, -1036.0, -1489.0, -2045.0, -2714.0, -10831.0])
    target = counts @ e + np.array([0.0, 7.8, 3.2])[[arms.state_of(f) for f in frames]]
    off = arms.fit_offset(frames, target)
    assert np.allclose(arms.offset_energy(off, frames), target, atol=1e-6)
    assert np.allclose(off["state"], [0, 7.8, 3.2], atol=1e-6)


def test_element_offset_cannot_change_gaps():
    frames = molecules(4)
    off = arms.fit_offset(frames, [f.info["REF_energy"] for f in frames], "element")
    o = arms.offset_energy(off, frames).reshape(-1, 3)
    assert np.allclose(o, o[:, :1])


def test_unseen_element_is_reported_and_unknown_element_fails():
    frames = molecules(1)       # C, F, S, H only
    assert arms.fit_offset(frames, np.zeros(3))["elements_not_in_training"] == [7, 8]
    with pytest.raises(ValueError):
        arms.element_counts([Atoms("Cl")])


# ---- networks
def test_missing_or_unknown_state_is_an_error():
    frames = molecules(1)
    pot = tiny_potential(frames)
    bad = frames[0].copy()
    del bad.info["total_charge"]
    with pytest.raises(KeyError):
        pot.graphs([bad])
    bad.info["total_charge"] = 2
    with pytest.raises(KeyError):
        pot.graphs([bad])


def test_predictions_do_not_depend_on_batching():
    frames = molecules(4)
    pot = tiny_potential(frames)
    e1, f1 = pot.predict(frames, 1)
    e5, f5 = pot.predict(frames, 5)
    assert np.allclose(e1, e5, atol=1e-4) and all(np.allclose(a, b, atol=1e-4) for a, b in zip(f1, f5))


def test_builtin_size_matches_project_1():
    net = arms.builtin_network(15.0, 1.0, 0.0)
    assert sum(p.numel() for p in net.parameters()) == 253_248      # Project 1 README, L = 1


def test_scratch_seed_controls_weights():
    frames = molecules(2)
    a, b, c = (torch.cat([p.flatten() for p in arms.new_scratch(frames, s).parameters()]) for s in (0, 0, 1))
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.skipif("P1_REPO" not in os.environ, reason="needs the Project 1 repository (P1_REPO)")
def test_inhouse_loader_matches_project_1_code(tmp_path):
    """A Built-in model made by the Project 1 code, saved as Project 1 saves it, gives the same
    energies and forces after loading here (with the Project 1 offset put back)."""
    sys.path.insert(0, str(Path(os.environ["P1_REPO"]).expanduser()))
    from models.data import loader, to_graphs, z_table_from
    from models.factory import ModelConfig, build_model
    from models.state import StateOffset
    torch.manual_seed(3)
    table, const = [[-10.0, -100.0, -120.0, -150.0, -160.0, -300.0]], [0.0, 8.0, 3.0]
    model = build_model("builtin", ModelConfig(), list(arms.ELEMENTS), StateOffset(np.array(table), const), 12.0, 1.7, 0.01)
    torch.save(model.state_dict(), tmp_path / "best_model.pt")
    cfg = {"args": {"model": "builtin", "seed": 3, "offset": "molecule"}, "model_config": vars(ModelConfig()),
           "stats": {"z_list": list(arms.ELEMENTS), "avg_num_neighbors": 12.0, "force_rms": 1.7, "shift": {"molecule": 0.01},
                     "offsets": {"molecule": {"element_table": table, "state_constant": const}}}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    frames = molecules(3)
    net, off, seed = arms.load_inhouse(tmp_path)
    e, f = arms.Potential(net, {"element": off["element_table"][0], "state": off["state_constant"]}).predict(frames)
    batch = next(iter(loader(to_graphs(frames, z_table_from(frames), 5.0), 99, shuffle=False)))
    out = model(batch.to_dict())
    assert seed == 3 and np.allclose(e, out["energy"].detach().numpy(), atol=2e-3)
    assert np.allclose(np.concatenate(f), out["forces"].detach().numpy(), atol=1e-4)


# ---- training loop
def test_loss_by_hand():
    e, f = loss_sums(torch.tensor([2.0, 4.0]), torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([2, 4]),
                      torch.tensor([0.0, 0.0]), torch.zeros(1, 3))
    assert float(e) == pytest.approx(2.0) and float(f) == pytest.approx(1.0)


def test_split_batch():
    assert split_batch([2, 0, 1], [40, 70, 30], 100) == [[2, 0], [1]]
    assert split_batch([0, 1], [150, 20], 100) == [[0], [1]]


def test_splitting_a_batch_does_not_change_the_step(tmp_path):
    """One step with everything in memory and one with a molecule at a time: same gradients."""
    frames, grads = molecules(4), []
    for max_atoms in (1000, 1):
        pot = tiny_potential(frames)
        pot.network.double()
        t = Trainer(pot, frames, frames[:3], Protocol(lr=1e-3, max_atoms=max_atoms), 0, tmp_path)
        t.train_step()
        grads.append(torch.cat([p.grad.flatten() for p in t.params]))
    assert torch.allclose(grads[0], grads[1], rtol=1e-6, atol=1e-10)


def test_batches_cover_every_structure_once_per_pass():
    for start in (0, 5):
        seen = np.concatenate([batch_indices(s, 17, 4, seed=1) for s in range(start, start + 5)])
        assert sorted(seen) == list(range(17))
    assert not np.array_equal(batch_indices(0, 17, 4, 1), batch_indices(0, 17, 4, 2))


def test_ema_swap_is_its_own_inverse():
    p = torch.nn.Parameter(torch.zeros(3))
    ema = EMA([p], 0.99)
    with torch.no_grad():
        p += 1.0
    ema.update()
    ema.swap()
    assert 0 < float(p[0].detach()) < 1
    ema.swap()
    assert torch.equal(p.detach(), torch.ones(3))


PROTOCOL = Protocol(lr=5e-3, max_steps=60, stage_one_max=40, eval_every=10, patience=1000)


def run(tmp, frames, protocol=PROTOCOL, stop_after=None):
    pot = tiny_potential(frames)
    t = Trainer(pot, frames[:12], frames[12:], protocol, 0, tmp)
    if stop_after:
        real, count = t.train_step, [0]

        def step():
            if count[0] == stop_after:
                raise KeyboardInterrupt
            count[0] += 1
            return real()
        t.train_step = step
    return pot, t.fit()


def test_training_lowers_the_loss_and_keeps_the_best(tmp_path):
    """Overfitting test: validated on its own six training structures, the loop must cut the
    loss at least fivefold, and the network it leaves behind must be the best one logged."""
    frames = molecules(2)
    pot = tiny_potential(frames)
    Trainer(pot, frames, frames, Protocol(lr=1e-2, max_steps=300, stage_one_max=240, eval_every=30), 0, tmp_path).fit()
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    one = [r["val_loss"] for r in rows if r["stage"] == 1]
    assert min(one) < 0.2 * one[0]
    best = min(r["val_loss"] for r in rows if r["stage"] == 2)
    e, f = pot.predict(frames)
    de = np.array([(a - b.info["REF_energy"]) / len(b) for a, b in zip(e, frames)])
    df = np.concatenate([(a - b.arrays["REF_forces"]).ravel() for a, b in zip(f, frames)])
    assert 100 * np.mean(de**2) + 10 * np.mean(df**2) == pytest.approx(best, rel=1e-3)


@pytest.mark.parametrize("stop_after", [25, 45])     # inside stage one, inside stage two
def test_resumed_run_equals_uninterrupted_run(tmp_path, stop_after):
    frames = molecules()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    pot_a, _ = run(tmp_path / "a", frames)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "b", frames, stop_after=stop_after)
    pot_b, _ = run(tmp_path / "b", frames)
    assert np.allclose(pot_a.predict(frames)[0], pot_b.predict(frames)[0], atol=1e-3)
    steps = [[(r["stage"], r["step"]) for r in map(json.loads, (tmp_path / d / "log.jsonl").read_text().splitlines())]
             for d in "ab"]
    assert steps[0] == steps[1]


def test_early_stopping(tmp_path):
    """With a learning rate of zero nothing improves, so each stage ends after `patience` steps."""
    _, res = run(tmp_path, molecules(), Protocol(lr=0.0, max_steps=60, stage_one_max=40, eval_every=10, patience=20))
    assert res["stop_reasons"] == ["early stop", "early stop"] and res["steps"] == 40


def test_frozen_layers_do_not_move(tmp_path):
    frames = molecules()
    pot = tiny_potential(frames)
    names = arms.freeze_lower_layers(pot.network)
    before = {n: p.detach().clone() for n, p in pot.network.named_parameters()}
    Trainer(pot, frames[:12], frames[12:], Protocol(lr=5e-3, max_steps=20, stage_one_max=10, eval_every=10), 0, tmp_path).fit()
    moved = {n for n, p in pot.network.named_parameters() if not torch.equal(p, before[n])}
    assert moved and not moved & set(names)


# ---- scores and checks
def test_errors_by_hand():
    frames = molecules(3)
    ref = np.array([f.info["REF_energy"] for f in frames])
    forces = [f.arrays["REF_forces"] + 0.01 for f in frames]
    e = ref + np.tile([0.0, 0.1, -0.2], 3)
    s = state_errors(frames, e, forces)
    assert s["cation"]["F_mae_meV_A"] == pytest.approx(10.0) and s["singlet"]["E_mae_meV_per_atom"] == pytest.approx(0, abs=1e-6)
    g = gap_errors(frames, e)
    assert g["IE"]["bias_meV"] == pytest.approx(100) and g["ST"]["bias_meV"] == pytest.approx(-200)
    assert g["n_geometries"] == 3 and gap_errors(frames, e, minima_only=True)["n_geometries"] == 2


def test_gap_errors_refuse_a_missing_state():
    frames = molecules(2)[:-1]
    with pytest.raises(ValueError, match="three states"):
        gap_errors(frames, np.zeros(5))


def test_physical_checks_pass_and_catch_collapsed_states():
    frames = molecules(2)
    pot = tiny_potential(frames)
    good = gap_errors(frames, [f.info["REF_energy"] for f in frames])
    assert physical_checks(pot, frames, good)["all_pass"]
    collapsed = gap_errors(frames, [frames[3 * (i // 3)].info["REF_energy"] + 0.05 * (i % 3) for i in range(6)])
    out = physical_checks(pot, frames, collapsed)
    assert not out["states"]["pass"] and not out["all_pass"]


def test_exported_file_matches_potential_through_ase(tmp_path):
    frames = molecules(2)
    pot = tiny_potential(frames)
    arms.export_mace(pot, tmp_path / "m.model")
    assert ase_check(tmp_path / "m.model", pot, frames)["pass"]
