"""Analyse finished classical runs (env: md).

    python scripts/md_analyse.py --boxes runs/md/toluene_n100_s1 runs/md/toluene_n100_s2 \
        runs/md/toluene_n100_s3 --gas runs/md/toluene_gas --out runs/md/toluene_classical.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlipft import md_analysis as an, md_systems as ms  # noqa: E402

RHO_EXP = 0.862170      # g/cm3, toluene 298.15 K and 0.1 MPa, NIST SRM 211d certificate
T = 298.15


def read_production(d: Path) -> dict[str, np.ndarray]:
    """Columns of all prodNNN.csv files of one run, joined in order."""
    files = sorted((d / "md").glob("prod*.csv"))
    if not files:
        raise FileNotFoundError(f"no production data in {d}/md")
    parts = []
    for f in files:
        if not f.with_suffix("").with_suffix(".state.xml").exists():
            print(f"note: {f} is unfinished and left out")
            continue
        parts.append(np.genfromtxt(f, delimiter=",", names=True, deletechars='"#'))
    x = np.concatenate([np.atleast_1d(p) for p in parts])
    find = lambda key: next((x[n] for n in x.dtype.names if key in n), None)  # noqa: E731
    return {"epot": find("Potential"), "density": find("Density"), "temp": find("Temperature")}


def structure(d: Path, meta: dict, t0_fraction: float) -> dict:
    """Centre-centre RDF and, for the hosts, the N-aryl twist; equilibrated frames only."""
    import mdtraj as md
    files = [f for f in sorted((d / "md").glob("prod*.dcd"))
             if f.with_suffix("").with_suffix(".state.xml").exists()]
    tr = md.load([str(f) for f in files], top=str(d / "topology.pdb"))
    tr = tr[int(t0_fraction * tr.n_frames):]
    m, n = meta["atoms_per_molecule"], meta["n_molecules"]
    x = tr.xyz.reshape(tr.n_frames, n, m, 3)
    atoms = list(tr.topology.atoms)[:m]
    bonds = [(a.index, b.index) for a, b in tr.topology.bonds if a.index < m]
    if meta["system"] == "toluene":
        centre_atoms, label = an.strip_chains(m, bonds), "ring centroid"
    else:
        centre_atoms, label = [a.index for a in atoms if a.element.symbol != "H"], "heavy-atom centroid"
    edges = tr.unitcell_lengths[:, 0]
    r, g = an.rdf(x[:, :, centre_atoms].mean(2), edges, float(edges.min() / 2))
    out = {"rdf_centre": label, "r_nm": r.round(4).tolist(), "g": g.round(4).tolist(),
           "frames": tr.n_frames}
    if meta["system"] != "toluene":
        tors = an.aryl_n_torsions([a.element.symbol for a in atoms], bonds)
        ang = np.concatenate([an.fold_to_90(an.dihedral_deg(*(x[:, :, i] for i in q))).ravel()
                              for q in tors])
        h, e = np.histogram(ang, bins=18, range=(0, 90), density=True)
        out.update(n_aryl_twist_deg={"mean": float(ang.mean()), "std": float(ang.std())},
                   twist_hist={"edges_deg": e.tolist(), "density": h.round(5).tolist()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boxes", type=Path, nargs="+", required=True)
    ap.add_argument("--gas", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    boxes, res = [], {}
    for d in a.boxes:
        meta = json.loads((d / "meta.json").read_text())
        s = read_production(d)
        rho, ep = an.summarise(s["density"]), an.summarise(s["epot"])
        frac = max(rho["fraction_discarded"], ep["fraction_discarded"])
        boxes.append({"dir": str(d), "seed": meta["seed"], "density": rho, "epot": ep,
                      "mean_temperature": float(s["temp"].mean()), **structure(d, meta, frac)})
        print(f"{d.name}: density {rho['mean']:.4f} +- {rho['err']:.4f} g/cm3 "
              f"(discarded {100 * rho['fraction_discarded']:.0f}%, g = {rho['g']:.0f}, "
              f"N_eff = {rho['n_eff']:.0f})")
    rm, re = [b["density"]["mean"] for b in boxes], [b["density"]["err"] for b in boxes]
    mean, err = an.combine_boxes(rm, re)
    res = {"system": meta["system"], "force_field": meta["force_field"], "boxes": boxes,
           "density_g_cm3": {"mean": mean, "err": err, "boxes_agree_2sigma": an.boxes_agree(rm, re)}}
    print(f"all boxes: density {mean:.4f} +- {err:.4f} g/cm3; boxes agree: "
          f"{res['density_g_cm3']['boxes_agree_2sigma']}")
    if meta["system"] == "toluene":
        res["density_g_cm3"]["experiment"] = RHO_EXP
        print(f"  experiment {RHO_EXP:.4f}; difference {100 * (mean / RHO_EXP - 1):+.1f}%")
    if a.gas:
        n = meta["n_molecules"]
        eg = an.summarise(read_production(a.gas)["epot"])
        hv = [an.heat_of_vaporisation(eg["mean"], b["epot"]["mean"], n, T) for b in boxes]
        he = [float(np.hypot(eg["err"], b["epot"]["err"] / n)) for b in boxes]
        hm, hs = an.combine_boxes(hv, he)
        exp = float(an.majer_svoboda_toluene(T))
        res["hvap_kj_mol"] = {"mean": hm, "err": hs, "per_box": hv, "experiment": exp,
                              "gas_epot": eg, "boxes_agree_2sigma": an.boxes_agree(hv, he)}
        print(f"heat of vaporisation {hm:.2f} +- {hs:.2f} kJ/mol; experiment {exp:.2f}")
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
