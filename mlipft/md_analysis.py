"""Analysis of the Step 5 MD runs: equilibration, uncertainties, density, heat of
vaporisation, radial distribution functions and the carbazole-aryl torsion.

Plain numpy, except detect_equilibration (pymbar, Chodera 2016).
"""

from __future__ import annotations

import numpy as np

R_KJ = 8.31446261815324e-3   # gas constant, kJ/(mol K)


# ---------- time series ----------

def equilibrated(x: np.ndarray, nskip: int = 10) -> dict:
    """pymbar's automatic choice of the first equilibrated sample t0 (the t0 that maximises the
    number of independent samples left), with statistical inefficiency g and N_eff."""
    from pymbar import timeseries
    x = np.asarray(x, float)
    if np.ptp(x) == 0:
        raise ValueError("constant series")
    t0, g, neff = timeseries.detect_equilibration(x, nskip=nskip)
    return {"t0": int(t0), "g": float(g), "n_eff": float(neff)}


def block_sem(x: np.ndarray, n_blocks: int = 5) -> float:
    """Standard error of the mean from n_blocks contiguous blocks (trailing remainder unused)."""
    x = np.asarray(x, float)
    m = len(x) // n_blocks
    if m < 1:
        raise ValueError("fewer samples than blocks")
    means = x[: m * n_blocks].reshape(n_blocks, m).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(n_blocks))


def summarise(x: np.ndarray, n_blocks: int = 5) -> dict:
    """Mean after automatic equilibration, with two error estimates: blocks, and
    std * sqrt(g / N). The larger one is reported as `err`."""
    x = np.asarray(x, float)
    eq = equilibrated(x)
    y = x[eq["t0"]:]
    sem_g = float(y.std(ddof=1) * np.sqrt(eq["g"] / len(y)))
    sem_b = block_sem(y, n_blocks)
    return {"mean": float(y.mean()), "err": max(sem_g, sem_b), "sem_blocks": sem_b, "sem_g": sem_g,
            **eq, "n": len(x), "fraction_discarded": eq["t0"] / len(x)}


def boxes_agree(means, errs, k: float = 2.0) -> bool:
    """True if every pair of independent boxes differs by at most k combined errors."""
    m, e = np.asarray(means, float), np.asarray(errs, float)
    return all(abs(m[i] - m[j]) <= k * np.hypot(e[i], e[j])
               for i in range(len(m)) for j in range(i))


def combine_boxes(means, errs) -> tuple[float, float]:
    """Mean over boxes; error = larger of the box-to-box standard error and the propagated one."""
    m, e = np.asarray(means, float), np.asarray(errs, float)
    n = len(m)
    prop = float(np.sqrt((e ** 2).sum()) / n)
    spread = float(m.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return float(m.mean()), max(prop, spread)


def heat_of_vaporisation(e_gas, e_liquid_total, n_molecules: int, temperature: float) -> float:
    """dHvap = <E_pot(gas)> - <E_pot(liquid)>/N + RT, kJ/mol (ideal gas, liquid pV neglected;
    kinetic energies cancel because both phases are classical at the same temperature)."""
    return float(e_gas - e_liquid_total / n_molecules + R_KJ * temperature)


def majer_svoboda_toluene(temperature: float) -> float:
    """Experimental dHvap of toluene (kJ/mol), Majer & Svoboda 1985 fit as given in the NIST
    WebBook: A exp(-beta Tr)(1 - Tr)^beta, valid 298-410 K."""
    a, beta, tc = 53.09, 0.2774, 591.7
    tr = temperature / tc
    return a * np.exp(-beta * tr) * (1 - tr) ** beta


# ---------- structure ----------

def neighbours(n_atoms: int, bonds) -> list[set[int]]:
    nb = [set() for _ in range(n_atoms)]
    for i, j in bonds:
        nb[i].add(j)
        nb[j].add(i)
    return nb


def strip_chains(n_atoms: int, bonds) -> list[int]:
    """Atoms left after repeatedly removing atoms with fewer than two bonds. For toluene this
    leaves exactly the six ring carbons (H atoms go first, then the methyl carbon)."""
    nb = neighbours(n_atoms, bonds)
    alive = set(range(n_atoms))
    while True:
        drop = {i for i in alive if len(nb[i] & alive) < 2}
        if not drop:
            return sorted(alive)
        alive -= drop


def aryl_n_torsions(symbols: list[str], bonds) -> list[tuple[int, int, int, int]]:
    """One (C, N, C, C) quadruple per carbazole N-aryl bond: the N-C bonds that are not in a ring
    (removing the bond disconnects the molecule)."""
    n = len(symbols)
    out = []
    for i, j in bonds:
        if {symbols[i], symbols[j]} != {"C", "N"}:
            continue
        nn, c = (i, j) if symbols[i] == "N" else (j, i)
        nb = neighbours(n, [b for b in bonds if set(b) != {i, j}])
        seen, todo = {nn}, [nn]
        while todo:
            for k in nb[todo.pop()] - seen:
                seen.add(k)
                todo.append(k)
        if c not in seen:
            out.append((min(nb[nn]), nn, c, min(nb[c])))
    return out


def dihedral_deg(p0, p1, p2, p3) -> np.ndarray:
    """Dihedral angle in degrees, -180..180 (arrays of shape (..., 3))."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.degrees(np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1)))


def fold_to_90(angle_deg: np.ndarray) -> np.ndarray:
    """Twist between two flat rings: 0 = coplanar, 90 = perpendicular (ring symmetry folded out)."""
    a = np.abs(np.asarray(angle_deg)) % 180.0
    return np.minimum(a, 180.0 - a)


def rdf(points: np.ndarray, edges: np.ndarray, r_max: float, n_bins: int = 100):
    """g(r) between molecular centres in a cubic box, minimum image.
    points (frames, molecules, 3), edges (frames,) in the same length unit. r_max must be at
    most half the smallest box edge, otherwise distances are missed."""
    if r_max > edges.min() / 2 + 1e-9:
        raise ValueError("r_max is larger than half the box")
    n = points.shape[1]
    iu = np.triu_indices(n, 1)
    bins = np.linspace(0, r_max, n_bins + 1)
    shell = 4 / 3 * np.pi * (bins[1:] ** 3 - bins[:-1] ** 3)
    g = np.zeros(n_bins)
    for p, L in zip(points, edges):
        d = p[iu[0]] - p[iu[1]]
        d -= L * np.round(d / L)
        h, _ = np.histogram(np.linalg.norm(d, axis=1), bins)
        g += h / (shell * len(iu[0]) / L ** 3)      # ideal-gas pair count in each shell
    return 0.5 * (bins[1:] + bins[:-1]), g / len(points)
