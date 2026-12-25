"""Find the fastest OpenMM CPU thread count for one built box (env: md, about 5 min).

    python scripts/md_threads.py --dir runs/md/toluene_n100_s1

Each count runs the same short NVT piece from the same minimised start. On a laptop with fast
and slow cores, using every logical CPU can be slower, because each MD step waits for the
slowest thread. The result changes speed only, not the physics.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlipft import md_systems as ms  # noqa: E402


def main() -> None:
    import openmm as mm
    from openmm import unit
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[2, 4, 6, 8, 12])
    ap.add_argument("--seconds", type=float, default=30.0, help="timed length per thread count")
    a = ap.parse_args()
    _, system, start, _ = ms.read_system(a.dir)
    results = {}
    for n in a.threads:
        integ = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, 1 / unit.picosecond,
                                            2 * unit.femtosecond)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"), {"Threads": str(n)})
        ctx.setPositions(start)
        if not results:                       # minimise once; later counts reuse this start
            mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=300)
            start = ctx.getState(positions=True).getPositions(asNumpy=True)
        ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, 1)
        integ.step(200)                       # warm-up, not timed
        steps, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < a.seconds:
            integ.step(100)
            steps += 100
        results[n] = steps * 2e-6 * 86400 / (time.perf_counter() - t0)
        print(f"{n:3d} threads: {results[n]:6.1f} ns/day", flush=True)
        del ctx, integ
    print(f"fastest: --threads {max(results, key=results.get)}")


if __name__ == "__main__":
    main()
