"""Choose which Project 1 xTB geometries get DFT labels (brief as revised on 2026-12-17).

Every chosen geometry is later labelled in all three states (singlet, cation, triplet),
so the unit of selection is a geometry, identified by (mol_id, geom_id).

How the choice is made, per split:
  1. Group the Project 1 records by geometry and keep only geometries that have all three
     state records at identical coordinates (anything else is listed as excluded, not
     dropped silently).
  2. Order the geometries inside each molecule by farthest-point sampling (FPS): the first
     one is either the xTB singlet minimum ("min") or a seeded random geometry ("random");
     each next one is the geometry whose interatomic distances differ most from all
     geometries already picked.
  3. Interleave the molecules round-robin (molecule order shuffled with a fixed seed):
     round 1 takes the first geometry of every molecule, round 2 the second, and so on,
     until n geometries are taken.
Because step 3 only ever appends, the first k geometries of the list are always a subset
of the first k+1. Learning-curve subsets are therefore prefixes of one list (nested).

Functions:
    group_geometries     records -> {(mol_id, geom_id): geometry dict}, plus exclusions
    distance_vector      all interatomic distances of one structure (rotation-invariant)
    fps_order            farthest-point order of one molecule's geometries
    round_robin          interleave per-molecule orders into one list of n geometries
    select_split         steps 1-3 for one split
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

STATES = ("singlet", "cation", "triplet")


def group_geometries(frames, atol: float = 1e-8):
    """Group labelled records (ASE Atoms) by (mol_id, geom_id).

    Returns (geoms, excluded). `geoms` maps (mol_id, geom_id) to a dict with symbols,
    positions, source, source_state, smiles and the three Project 1 hashes. A geometry is
    excluded, with a reason, if a state is missing or duplicated, or if its three records
    do not share the same elements and coordinates.
    """
    records = defaultdict(list)
    for at in frames:
        records[(str(at.info["mol_id"]), int(at.info["geom_id"]))].append(at)

    geoms, excluded = {}, []
    for key, recs in sorted(records.items()):
        states = [str(r.info["state"]) for r in recs]
        if sorted(states) != sorted(STATES):
            excluded.append({"mol_id": key[0], "geom_id": key[1], "reason": f"states {sorted(states)}"})
            continue
        by_state = {str(r.info["state"]): r for r in recs}
        ref = by_state["singlet"]
        same = all(
            by_state[s].get_chemical_symbols() == ref.get_chemical_symbols()
            and np.allclose(by_state[s].positions, ref.positions, atol=atol)
            for s in STATES
        )
        if not same:
            excluded.append({"mol_id": key[0], "geom_id": key[1], "reason": "state records differ in geometry"})
            continue
        geoms[key] = {
            "mol_id": key[0],
            "geom_id": key[1],
            "symbols": ref.get_chemical_symbols(),
            "positions": np.array(ref.positions, dtype=float),
            "source": str(ref.info.get("source")),
            "source_state": str(ref.info.get("source_state")),
            "smiles": str(ref.info.get("smiles")),
            "p1_hashes": {s: str(by_state[s].info.get("hash")) for s in STATES},
        }
    return geoms, excluded


def distance_vector(positions: np.ndarray) -> np.ndarray:
    """All N(N-1)/2 interatomic distances, in a fixed atom-pair order.

    Distances do not change under rotation or translation, so two copies of the same shape
    give the same vector. Within one molecule the atom order is the same for every
    geometry, so the vectors of two geometries can be compared element by element.
    """
    pos = np.asarray(positions, dtype=float)
    i, j = np.triu_indices(len(pos), k=1)
    return np.linalg.norm(pos[i] - pos[j], axis=1)


def fps_order(vectors: np.ndarray, first: int) -> list[int]:
    """Farthest-point order of the rows of `vectors`, starting at row `first`.

    At each step, every remaining row's distance to the picked set is its distance to the
    nearest picked row; the row with the largest such distance is picked next. Ties go to
    the lowest index, so the order is deterministic.
    """
    vectors = np.asarray(vectors, dtype=float)
    n = len(vectors)
    order = [first]
    nearest = np.linalg.norm(vectors - vectors[first], axis=1)  # distance to picked set
    nearest[first] = -np.inf  # never pick it again
    while len(order) < n:
        nxt = int(np.argmax(nearest))
        order.append(nxt)
        nearest = np.minimum(nearest, np.linalg.norm(vectors - vectors[nxt], axis=1))
        nearest[order] = -np.inf
    return order


def round_robin(per_molecule: dict[str, list], n: int, rng: np.random.Generator) -> list:
    """Interleave per-molecule lists: round 1 takes item 0 of each molecule, round 2 item 1...

    The molecule order inside each round is one seeded shuffle, used for every round.
    Stops after n items; raises ValueError if the molecules hold fewer than n in total.
    """
    total = sum(len(v) for v in per_molecule.values())
    if n > total:
        raise ValueError(f"asked for {n} geometries, only {total} available")
    mols = sorted(per_molecule)
    rng.shuffle(mols)
    out, rnd = [], 0
    while len(out) < n:
        for m in mols:
            if rnd < len(per_molecule[m]) and len(out) < n:
                out.append(per_molecule[m][rnd])
        rnd += 1
    return out


def select_split(geoms: dict, n: int, start: str, seed: int) -> list[dict]:
    """Steps 2 and 3 of the module docstring for one split; returns n geometry dicts in order.

    start="min": each molecule starts at its xTB singlet minimum (source "min",
    source_state "singlet"), so test and held-out sets contain the minima used for
    vertical IE and S-T gaps. A molecule without that minimum raises ValueError.
    start="random": each molecule starts at a seeded random geometry, so small training
    subsets are not made of minima only (forces near zero carry little information).
    """
    if start not in ("min", "random"):
        raise ValueError("start must be 'min' or 'random'")
    rng = np.random.default_rng(seed)
    by_mol = defaultdict(list)
    for key in sorted(geoms):
        by_mol[key[0]].append(geoms[key])

    per_molecule = {}
    for mol_id in sorted(by_mol):
        items = by_mol[mol_id]
        if start == "min":
            mins = [k for k, g in enumerate(items) if g["source"] == "min" and g["source_state"] == "singlet"]
            if len(mins) != 1:
                raise ValueError(f"{mol_id}: expected one singlet minimum, found {len(mins)}")
            first = mins[0]
        else:
            first = int(rng.integers(len(items)))
        vecs = np.stack([distance_vector(g["positions"]) for g in items])
        per_molecule[mol_id] = [items[k] for k in fps_order(vecs, first)]

    chosen = round_robin(per_molecule, n, rng)
    for rank, g in enumerate(chosen):
        g["order"] = rank
    return chosen
