"""One training loop for every arm: same loss, optimiser, schedule, step budget and early
stopping (DECISIONS_LOG rows 5, 6 and the training-protocol row). Only the starting weights,
the learning rate and the frozen layers differ between arms.

Budget is counted in optimiser steps of 4 structures, not epochs, so a small subset gets as
many updates as a large one.

    stage one   loss weights energy : forces = 1 : 10,   learning rate lr
    stage two   loss weights 100 : 10,                    learning rate lr / 10
(the two stages of Project 1). A stage ends when the validation loss has not improved for
`patience` steps, or at its step limit. Stage two starts from the best stage-one weights, and
the final model is the best stage-two model on validation.

Functions:
    loss_sums        squared errors of energy per atom and of forces
    split_batch      memory-saving pieces of one batch
    batch_indices    which structures step k uses (depends only on seed and k)
    EMA              running average of the weights, used for validation and the final model
    Trainer          the loop, with resume after an interruption
"""

from __future__ import annotations

import json
import math
import os
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from mlipft.arms import Potential, offset_energy


@dataclass
class Protocol:
    """Identical for every arm except lr (LEARNING_RATE below)."""

    lr: float
    batch_size: int = 4
    max_steps: int = 6000            # both stages together
    stage_one_max: int = 4500        # 75% of the budget, as in Project 1
    eval_every: int = 250
    patience: int = 1000             # steps without a better validation loss
    weights_one: tuple = (1.0, 10.0)     # energy, forces
    weights_two: tuple = (100.0, 10.0)
    stage_two_lr_factor: float = 0.1
    ema_decay: float = 0.99
    clip: float = 10.0
    max_atoms: int = 100             # atoms held in memory at once; does not change the result


LEARNING_RATE = {"naive": 1e-4, "frozen": 1e-4, "inhouse": 1e-3, "scratch": 1e-2}


def loss_sums(energy, forces, n_atoms, energy_ref, forces_ref):
    """((E - E_ref) / N)^2 summed over structures, and (F - F_ref)^2 summed over components."""
    return (((energy - energy_ref) / n_atoms) ** 2).sum(), ((forces - forces_ref) ** 2).sum()


def split_batch(indices, atoms, max_atoms: int) -> list[list[int]]:
    """Cut one batch into consecutive pieces of at most max_atoms atoms (a larger single
    molecule is a piece of its own). The gradients of the pieces add up to the gradient of the
    whole batch, so only the memory changes."""
    pieces, total = [[]], 0
    for i in indices:
        if pieces[-1] and total + atoms[i] > max_atoms:
            pieces.append([])
            total = 0
        pieces[-1].append(int(i))
        total += atoms[i]
    return pieces


def batch_indices(step: int, n: int, batch_size: int, seed: int) -> np.ndarray:
    """Structures used by optimiser step `step` (from 0). Each pass over the data is a new
    random order set by (seed, pass number); the last, smaller batch of a pass is kept.
    Nothing is stored between steps, so a resumed run sees exactly the same batches."""
    per_pass = math.ceil(n / batch_size)
    order = np.random.default_rng([seed, step // per_pass]).permutation(n)
    i = step % per_pass
    return order[i * batch_size:(i + 1) * batch_size]


class EMA:
    """Exponential moving average of the trainable weights. The decay rises from 0.1 to its
    final value during the first steps, so the average is not dominated by the start."""

    def __init__(self, params, decay: float):
        self.params, self.decay, self.n = list(params), decay, 0
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for s, p in zip(self.shadow, self.params):
            s.lerp_(p, 1 - d)

    def swap(self):
        """Exchange averaged and current weights (call again to undo); no memory is copied."""
        for i, p in enumerate(self.params):
            p.data, self.shadow[i] = self.shadow[i], p.data


def peak_ram_gb() -> float:
    """Largest resident memory of this process so far (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def _save(obj, path: Path):
    """Write to a temporary name first: an interrupted write never replaces a good file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Trainer:
    def __init__(self, potential: Potential, train, val, protocol: Protocol, seed: int, run_dir: Path):
        self.pot, self.p, self.seed, self.dir = potential, protocol, seed, Path(run_dir)
        self.train_frames, self.val_frames = train, val
        self.graphs, self.val_graphs = potential.graphs(train), potential.graphs(val)
        # labels minus the fixed offset, computed in float64 before any rounding to float32
        self.target = np.array([f.info["REF_energy"] for f in train]) - offset_energy(potential.offset, train)
        self.forces = [f.arrays["REF_forces"] for f in train]
        self.atoms = [len(f) for f in train]
        self.params = [p for p in potential.network.parameters() if p.requires_grad]
        self.step = self.stage_start = 0
        self.stage, self.train_seconds, self.stop_reasons = 1, 0.0, []
        self._start_stage()

    # ---- stages
    def _start_stage(self):
        """Fresh optimiser and weight average; the validation loss changes with the weights,
        so the record of the best model starts again."""
        lr = self.p.lr * (self.p.stage_two_lr_factor if self.stage == 2 else 1.0)
        self.weights = self.p.weights_one if self.stage == 1 else self.p.weights_two
        self.opt = torch.optim.Adam(self.params, lr=lr, amsgrad=True)
        self.ema = EMA(self.params, self.p.ema_decay)
        self.best, self.best_step, self.stage_start = math.inf, self.step, self.step

    def _stage_limit(self) -> int:
        return self.p.stage_one_max if self.stage == 1 else self.p.max_steps

    # ---- one optimiser step
    def train_step(self) -> float:
        idx = batch_indices(self.step, len(self.graphs), self.p.batch_size, self.seed)
        t0 = time.perf_counter()
        self.pot.network.train()
        self.opt.zero_grad(set_to_none=True)
        # the loss is a mean over the whole batch: divide each piece's sum by the batch totals
        n_structures, n_components = len(idx), 3 * sum(self.atoms[i] for i in idx)
        loss = 0.0
        for piece in split_batch(idx, self.atoms, self.p.max_atoms):
            energy, forces, n = self.pot.run([self.graphs[i] for i in piece], training=True)
            e_sum, f_sum = loss_sums(
                energy, forces, n, torch.as_tensor(self.target[piece], dtype=energy.dtype),
                torch.as_tensor(np.concatenate([self.forces[i] for i in piece]), dtype=forces.dtype))
            part = self.weights[0] * e_sum / n_structures + self.weights[1] * f_sum / n_components
            part.backward()
            loss += float(part.detach())
        if not math.isfinite(loss):
            raise FloatingPointError(f"loss is not finite at step {self.step}")
        torch.nn.utils.clip_grad_norm_(self.params, self.p.clip)
        self.opt.step()
        self.ema.update()
        self.step += 1
        self.train_seconds += time.perf_counter() - t0
        return loss

    # ---- validation with the averaged weights
    def validate(self) -> dict:
        self.ema.swap()
        try:
            e, f = self.pot.predict(self.val_frames, self.p.batch_size, self.val_graphs)
            de = np.array([(x - fr.info["REF_energy"]) / len(fr) for x, fr in zip(e, self.val_frames)])
            df = np.concatenate([(x - fr.arrays["REF_forces"]).ravel() for x, fr in zip(f, self.val_frames)])
            loss = self.weights[0] * float(np.mean(de**2)) + self.weights[1] * float(np.mean(df**2))
            row = {"step": self.step, "stage": self.stage, "val_loss": loss,
                   "val_E_mae_meV_per_atom": 1000 * float(np.abs(de).mean()),
                   "val_F_mae_meV_A": 1000 * float(np.abs(df).mean())}
            if loss < self.best:        # a NaN loss is never better
                self.best, self.best_step, row["best"] = loss, self.step, True
                _save(self.pot.network.state_dict(), self.dir / "best.pt")
            return row
        finally:
            self.ema.swap()

    # ---- resume
    def save(self):
        _save({"network": self.pot.network.state_dict(), "opt": self.opt.state_dict(),
               "shadow": self.ema.shadow, "ema_n": self.ema.n,
               **{k: getattr(self, k) for k in self._STATE}}, self.dir / "last.pt")

    _STATE = ("step", "stage", "stage_start", "best", "best_step", "train_seconds", "stop_reasons")

    def try_resume(self) -> bool:
        if not (self.dir / "last.pt").exists():
            return False
        # mmap reads tensors from disk when they are copied, so the 1 GB file of MACE-OMOL-0
        # is never held in RAM next to the model and the optimiser
        ck = torch.load(self.dir / "last.pt", map_location="cpu", weights_only=False, mmap=True)
        self.stage = ck["stage"]
        self.pot.network.load_state_dict(ck["network"])
        self._start_stage()
        self.opt.load_state_dict(ck["opt"])
        self.ema.n = ck["ema_n"]
        for mine, saved in zip(self.ema.shadow, ck["shadow"], strict=True):
            mine.copy_(saved)
        for k in self._STATE:
            setattr(self, k, ck[k])
        # drop log lines written after the checkpoint, so no step appears twice
        log = self.dir / "log.jsonl"
        rows = [r for r in map(json.loads, log.read_text().splitlines())
                if (r["stage"], r["step"]) <= (self.stage, self.step)]
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return True

    # ---- the loop
    def _record(self, losses):
        row = self.validate()
        row.update(train_loss=float(np.mean(losses)) if losses else None,
                   train_hours=self.train_seconds / 3600, peak_ram_gb=peak_ram_gb())
        with open(self.dir / "log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"stage {row['stage']} step {row['step']:5d}  val E {row['val_E_mae_meV_per_atom']:.2f} meV/atom  "
              f"F {row['val_F_mae_meV_A']:.1f} meV/A  loss {row['val_loss']:.5f}{' *' if row.get('best') else ''}  "
              f"{row['train_hours']:.2f} h  {row['peak_ram_gb']:.2f} GB", flush=True)

    def fit(self) -> dict:
        """Run both stages to the end and leave the best stage-two weights in the network."""
        if not self.try_resume():
            self._record([])                       # the starting point can be the best model
        while True:
            limit = self._stage_limit()
            while self.step < limit and self.step - self.best_step < self.p.patience:
                n = min(self.p.eval_every, limit - self.step)
                self._record([self.train_step() for _ in range(n)])
                self.save()
            self.stop_reasons.append("early stop" if self.step - self.best_step >= self.p.patience
                                     else "step limit")
            self.pot.network.load_state_dict(torch.load(self.dir / "best.pt", weights_only=False, mmap=True))
            if self.stage == 2:
                break
            self.stage = 2
            self._start_stage()
            self._record([])
            self.save()
        return {"steps": self.step, "best_step": self.best_step, "stop_reasons": self.stop_reasons,
                "train_hours": self.train_seconds / 3600, "peak_ram_gb": peak_ram_gb(),
                "protocol": asdict(self.p)}
