"""MACE models inside OpenMM (through OpenMM-ML) for Step 5: set-up, checks and timing.

OpenMM-ML computes energy and forces with PyTorch and OpenMM only moves the atoms, so the
cost per MD step is one model evaluation. OpenMM-ML and mace-torch are other people's code.
"""

from __future__ import annotations

import numpy as np

EV_KJ = 96.4853            # the factor OpenMM-ML uses
STATES = (("singlet", 0, 1), ("cation", 1, 2), ("triplet", 0, 3))


def ps_per_day(seconds_per_step: float, dt_fs: float) -> float:
    return 86400.0 / seconds_per_step * dt_fs / 1000.0


def steady_step_time(step_seconds, n_skip: int = 3) -> dict:
    """Median and spread of the step times after n_skip warm-up steps (the first evaluations
    include compilation and memory allocation)."""
    t = np.asarray(step_seconds, float)[n_skip:]
    if len(t) < 5:
        raise ValueError("need at least 5 timed steps after warm-up")
    return {"median_s": float(np.median(t)), "p10_s": float(np.percentile(t, 10)),
            "p90_s": float(np.percentile(t, 90)), "n_timed": len(t)}


def ml_system(topology, model: str, charge: int, multiplicity: int, precision: str, device: str,
              energy_type: str = "interaction_energy"):
    """OpenMM System whose only force is the MACE model. `model` is a file path (base or
    fine-tuned), loaded through OpenMM-ML's generic 'mace' entry, so that every model takes
    the same code path. No constraints: C-H bonds are flexible."""
    from openmmml import MLPotential
    return MLPotential("mace", modelPath=model).createSystem(
        topology, charge=charge, multiplicity=multiplicity, precision=precision, device=device,
        returnEnergyType=energy_type)


def context_for(system, positions_nm, box_nm=None, dt_fs: float = 1.0, temperature: float = 298.15,
                seed: int = 1):
    """Langevin (1/ps) context at the given positions; box_nm (3x3) for periodic systems."""
    import openmm as mm
    from openmm import unit
    integ = mm.LangevinMiddleIntegrator(temperature * unit.kelvin, 1 / unit.picosecond,
                                        dt_fs * unit.femtosecond)
    integ.setRandomNumberSeed(seed)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"))
    if box_nm is not None:
        ctx.setPeriodicBoxVectors(*(np.asarray(box_nm) * unit.nanometer))
    ctx.setPositions(np.asarray(positions_nm) * unit.nanometer)
    return ctx


def energy_forces(ctx) -> tuple[float, np.ndarray]:
    """(kJ/mol, kJ/mol/nm)"""
    from openmm import unit
    s = ctx.getState(energy=True, forces=True)
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))


def directional_force_error(ctx, positions_nm, h_nm: float = 1e-4, seed: int = 0) -> float:
    """|F.u + dE/du| along one random unit direction u over all atoms (meV/Angstrom), by central
    differences. Zero if the forces are the gradient of the energy."""
    from openmm import unit
    x = np.asarray(positions_nm, float)
    u = np.random.default_rng(seed).normal(size=x.shape)
    u /= np.linalg.norm(u)
    e = []
    for s in (+1, -1):
        ctx.setPositions((x + s * h_nm * u) * unit.nanometer)
        e.append(energy_forces(ctx)[0])
    ctx.setPositions(x * unit.nanometer)
    f = energy_forces(ctx)[1]
    slope = (e[0] - e[1]) / (2 * h_nm)                   # kJ/mol/nm
    return abs(float((f * u).sum()) + slope) / EV_KJ / 10 * 1000
