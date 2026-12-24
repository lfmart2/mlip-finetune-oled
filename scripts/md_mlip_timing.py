"""Check and time a MACE model as the MD engine for one box.

    # checks on one gas-phase toluene in the three states (float64, about 1 min)
    python scripts/md_mlip_timing.py --check runs/md/toluene_gas --model $MODEL --out runs/md_timing/check.json
    # timing on one periodic box
    python scripts/md_mlip_timing.py --box runs/md/timing_toluene_n16 --model $MODEL \
        --steps 20 --out runs/md_timing/n16.json

The box starts from the last frame of the classical `relax` run. NVT, Langevin, flexible
C-H bonds. The checks: OpenMM-ML against the separate ASE calculator of mace-torch (energy and
forces), forces against finite differences, and the three states giving different energies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlipft import md_mlip as mm_, md_systems as ms  # noqa: E402

GATE_PS_PER_DAY = 10.0       # DECISIONS_LOG row 4
TOL_E_MEV, TOL_F, TOL_FD, TOL_STATES_EV = 0.1, 0.1, 1.0, 0.5   # meV, meV/A, meV/A, eV


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_checks(d: Path, model: str, device: str) -> dict:
    from ase import Atoms
    from mace.calculators import MACECalculator
    top, _, pos, _ = ms.read_system(d)
    atoms = Atoms([a.element.symbol for a in top.atoms()], positions=pos * 10)
    calc = MACECalculator(model_paths=model, device=device, default_dtype="float64")
    out, energies = {}, {}
    for name, q, m in mm_.STATES:
        ctx = mm_.context_for(mm_.ml_system(top, model, q, m, "double", device, "energy"), pos)
        e, f = mm_.energy_forces(ctx)
        atoms.info.update(charge=q, spin=m)
        calc.reset()                       # ASE caches results and ignores atoms.info changes
        atoms.calc = calc
        de = abs(e / mm_.EV_KJ - atoms.get_potential_energy()) * 1000
        df = np.abs(f / mm_.EV_KJ / 10 - atoms.get_forces()).max() * 1000
        fd = mm_.directional_force_error(ctx, pos)
        energies[name] = e / mm_.EV_KJ
        out[name] = {"openmm_minus_ase_meV": de, "max_force_diff_meV_A": df, "fd_error_meV_A": fd,
                     "ok": bool(de < TOL_E_MEV and df < TOL_F and fd < TOL_FD)}
        print(f"{'PASS' if out[name]['ok'] else 'FAIL'} {name}: OpenMM-ASE {de:.2e} meV, "
              f"{df:.2e} meV/A; finite differences {fd:.2e} meV/A")
    gaps = {"ionisation_eV": energies["cation"] - energies["singlet"],
            "triplet_eV": energies["triplet"] - energies["singlet"]}
    ok = min(gaps.values()) > TOL_STATES_EV
    print(f"{'PASS' if ok else 'FAIL'} states: cation - singlet {gaps['ionisation_eV']:.3f} eV, "
          f"triplet - singlet {gaps['triplet_eV']:.3f} eV")
    return {"states": out, "gaps": gaps, "all_pass": bool(ok and all(s["ok"] for s in out.values()))}


def run_timing(d: Path, a) -> dict:
    import openmm as mm
    from openmm import unit
    top, _, pos, meta = ms.read_system(d)
    f = d / "md" / "nvt.state.xml"
    if not f.exists():
        raise SystemExit(f"{f} missing: run md_classical.py --protocol relax on this box first")
    st = mm.XmlSerializer.deserialize(f.read_text())
    pos = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    system = mm_.ml_system(top, a.model, 0, 1, a.precision, a.device)
    ctx = mm_.context_for(system, pos, box, a.dt_fs)
    ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, 1)
    integ, times = ctx.getIntegrator(), []
    for k in range(a.steps):
        t0 = time.perf_counter()
        integ.step(1)                      # one model evaluation; asking for the energy here
                                           # would add a second one and double the time
        times.append(time.perf_counter() - t0)
        if k < 5 or (k + 1) % 10 == 0:
            print(f"step {k + 1}: {times[-1]:.2f} s", flush=True)
    s = ctx.getState(energy=True)
    n = system.getNumParticles()
    temp = s.getKineticEnergy() / (1.5 * n * unit.MOLAR_GAS_CONSTANT_R)
    t = mm_.steady_step_time(times)
    ppd = mm_.ps_per_day(t["median_s"], a.dt_fs)
    print(f"{d.name}: {n} atoms, {t['median_s']:.2f} s per step, {ppd:.1f} ps/day at {a.dt_fs} fs "
          f"-> {'PASS' if ppd >= GATE_PS_PER_DAY else 'FAIL'} (gate {GATE_PS_PER_DAY:g} ps/day)")
    return {"box": str(d), "n_molecules": meta["n_molecules"], "n_atoms": n,
            "edge_nm": float(box[0][0]), "step_seconds": times, **t, "ps_per_day": ppd,
            "gate_pass": ppd >= GATE_PS_PER_DAY,
            "temperature_at_end_K": float(temp.value_in_unit(unit.kelvin))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", type=Path, help="gas-phase build folder")
    g.add_argument("--box", type=Path, help="periodic build folder, after the relax run")
    ap.add_argument("--model", required=True, help="path of a MACE model file")
    ap.add_argument("--precision", choices=("single", "double"), default="single")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--dt-fs", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    a.model = str(Path(a.model).expanduser())
    res = run_checks(a.check, a.model, a.device) if a.check else run_timing(a.box, a)
    res.update(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), model=Path(a.model).name,
        model_sha256=sha256(Path(a.model)), precision="double" if a.check else a.precision,
        device=a.device, dt_fs=a.dt_fs, torch_threads=torch.get_num_threads(),
        cpu_count=os.cpu_count(),
        peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2),
        peak_gpu_gb=(round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
                     if a.device == "cuda" else None),
        gpu=torch.cuda.get_device_name(0) if a.device == "cuda" else None,
        versions={p: ms.package_version(p) for p in ("openmm", "openmmml", "mace-torch", "torch", "numpy")})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"peak RAM {res['peak_rss_gb']} GB, GPU {res['peak_gpu_gb']} GB -> {a.out}")
    if a.check and not res["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
