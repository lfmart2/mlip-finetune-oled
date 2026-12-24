"""Classical MD protocols (OpenFF Sage in OpenMM) for Step 5.

A protocol is a list of stages. Each finished stage saves `<stage>.state.xml` (positions,
velocities, box), so a run that is interrupted continues at the first unfinished stage.
Production is cut into 0.5 ns stages for the same reason.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

T_TOLUENE, T_HOST, T_ANNEAL = 298.15, 300.0, 600.0     # K
PRESSURE_BAR = 1.0
CHUNK_NS = 0.5


@dataclass(frozen=True)
class Stage:
    name: str
    npt: bool            # True: Monte Carlo barostat at 1 bar; False: fixed volume
    t_start: float       # K
    t_end: float         # K; different from t_start only while cooling
    ns: float
    production: bool = False   # only production stages are analysed


def _production(npt: bool, temp: float, ns: float) -> list[Stage]:
    n = max(1, round(ns / CHUNK_NS))
    return [Stage(f"prod{i:03d}", npt, temp, temp, ns / n, True) for i in range(n)]


def protocol(kind: str, prod_ns: float, scale: float = 1.0) -> list[Stage]:
    """kind: 'liquid' (toluene), 'host' (melt, cool, 300 K), 'gas' (one molecule) or 'relax'
    (short NVT, only to make starting frames for the MLIP timing).
    scale shortens the equilibration stages for smoke tests; keep 1.0 for real runs."""
    if kind == "liquid":
        eq = [Stage("nvt", False, T_TOLUENE, T_TOLUENE, 0.1 * scale),
              Stage("npt_eq", True, T_TOLUENE, T_TOLUENE, 0.5 * scale)]
        return eq + _production(True, T_TOLUENE, prod_ns)
    if kind == "host":
        eq = [Stage("nvt", False, T_ANNEAL, T_ANNEAL, 0.1 * scale),
              Stage("compress", True, T_ANNEAL, T_ANNEAL, 2.0 * scale),
              Stage("cool", True, T_ANNEAL, T_HOST, 3.0 * scale)]
        return eq + _production(True, T_HOST, prod_ns)
    if kind == "gas":
        return _production(False, T_TOLUENE, prod_ns)
    if kind == "relax":
        return [Stage("nvt", False, T_TOLUENE, T_TOLUENE, 0.1 * scale)]
    raise ValueError(f"unknown protocol {kind!r}")


def ramp_temperatures(t_start: float, t_end: float, n: int) -> list[float]:
    """n equal temperature steps; the last one equals t_end."""
    if n < 1:
        raise ValueError("n must be at least 1")
    return [t_start + (t_end - t_start) * (i + 1) / n for i in range(n)]


def run_stage(stage: Stage, topology, system_xml: str, start, out: Path, *, dt_fs: float = 2.0,
              seed: int = 1, threads: int | None = None, report_ps: float = 1.0,
              frame_ps: float = 5.0, minimise: bool = False):
    """Run one stage from `start` (an OpenMM State, or positions in nm) and return its last State."""
    import openmm as mm
    from openmm import app, unit
    system = mm.XmlSerializer.deserialize(system_xml)
    if stage.npt:
        baro = mm.MonteCarloBarostat(PRESSURE_BAR * unit.bar, stage.t_start * unit.kelvin, 25)
        baro.setRandomNumberSeed(seed)
        system.addForce(baro)
    integ = mm.LangevinMiddleIntegrator(stage.t_start * unit.kelvin, 1 / unit.picosecond,
                                        dt_fs * unit.femtosecond)
    integ.setRandomNumberSeed(seed)
    # one gas molecule is too small to share between threads: the plain Reference platform is faster
    small = system.getNumParticles() < 100
    platform = mm.Platform.getPlatformByName("Reference" if small else "CPU")
    props = {"Threads": str(threads)} if threads and not small else {}
    sim = app.Simulation(topology, system, integ, platform, props)
    if hasattr(start, "getPositions"):
        if start.getPeriodicBoxVectors() is not None and system.usesPeriodicBoundaryConditions():
            sim.context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())
        sim.context.setPositions(start.getPositions())
        sim.context.setVelocities(start.getVelocities())
    else:
        sim.context.setPositions(start * unit.nanometer)
    if minimise:
        sim.minimizeEnergy()
        sim.context.setVelocitiesToTemperature(stage.t_start * unit.kelvin, seed)

    periodic = system.usesPeriodicBoundaryConditions()
    n_steps = max(1, round(stage.ns * 1e6 / dt_fs))
    every = max(1, round(report_ps * 1000 / dt_fs))
    sim.reporters.append(app.StateDataReporter(
        str(out / f"{stage.name}.csv"), every, time=True, potentialEnergy=True,
        temperature=True, volume=periodic, density=periodic))
    if stage.production and periodic:
        sim.reporters.append(app.DCDReporter(str(out / f"{stage.name}.dcd"),
                                             max(1, round(frame_ps * 1000 / dt_fs)),
                                             enforcePeriodicBox=True))
    if stage.t_start == stage.t_end:
        sim.step(n_steps)
    else:                                   # stepwise cooling; thermostat and barostat together
        n_ramp = min(60, n_steps)
        for t in ramp_temperatures(stage.t_start, stage.t_end, n_ramp):
            integ.setTemperature(t * unit.kelvin)
            if stage.npt:
                sim.context.setParameter(mm.MonteCarloBarostat.Temperature(), t)
            sim.step(max(1, n_steps // n_ramp))
    return sim.context.getState(positions=True, velocities=True, energy=True,
                                enforcePeriodicBox=periodic)


def run_protocol(stages: list[Stage], topology, system_xml: str, positions_nm, out: Path,
                 log=print, **kw) -> list[dict]:
    """Run the unfinished stages in order; returns one timing record per stage run now."""
    import time

    import openmm as mm
    out.mkdir(parents=True, exist_ok=True)
    state, records = positions_nm, []
    for k, st in enumerate(stages):
        done = out / f"{st.name}.state.xml"
        if done.exists():
            state = mm.XmlSerializer.deserialize(done.read_text())
            log(f"{st.name}: already finished, skipped")
            continue
        t0 = time.perf_counter()
        # a different seed per stage, or every production chunk would repeat the same noise
        args = {**kw, "seed": kw.get("seed", 1) * 1000 + k}
        state = run_stage(st, topology, system_xml, state, out, minimise=(k == 0), **args)
        tmp = done.with_suffix(".tmp")
        tmp.write_text(mm.XmlSerializer.serialize(state))
        tmp.replace(done)                   # atomic: a half-written state is never "finished"
        wall = time.perf_counter() - t0
        records.append({**asdict(st), "wall_s": round(wall, 1),
                        "ns_per_day": round(st.ns * 86400 / wall, 1)})
        log(f"{st.name}: {st.ns:g} ns in {wall:.0f} s ({records[-1]['ns_per_day']} ns/day)")
    return records
