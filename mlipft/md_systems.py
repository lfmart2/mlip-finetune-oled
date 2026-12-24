"""Build periodic boxes for the condensed-phase tests (Step 5): liquid toluene and an
amorphous OLED host (mCP or CBP).

What each function does, in the order they are used:
  box_edge_nm         cubic box edge that gives N molecules a chosen mass density
  packmol_input       text input for Packmol (random placement without overlaps)
  pack_box            runs Packmol, returns coordinates in nm
  parametrise         assigns OpenFF Sage parameters and returns an OpenMM System
  write_system/read_system   save and load (topology PDB, system XML, positions, metadata)

OpenFF Sage, Packmol, Interchange and OpenMM are other people's software; this file only
chooses the systems, densities, seeds and settings.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

AVOGADRO = 6.02214076e23
FORCE_FIELD = "openff-2.3.0.offxml"   # Sage 2.3.0; charges from the AshGC (NAGL) model it names

# smiles, density used to PACK the box (g/cm3; the NPT run then finds its own density)
SYSTEMS = {
    # packed 10% below the experimental 0.8622 g/cm3 so that Packmol converges easily
    "toluene": {"smiles": "Cc1ccccc1", "pack_density": 0.78, "n_default": 100},
    # hosts are packed at low density and compressed by the annealing protocol
    "mcp": {"smiles": "c1cc(cc(c1)n1c2ccccc2c2ccccc12)n1c2ccccc2c2ccccc12",
            "pack_density": 0.60, "n_default": 32},
    "cbp": {"smiles": "c1ccc2c(c1)c1ccccc1n2-c1ccc(cc1)-c1ccc(cc1)n1c2ccccc2c2ccccc12",
            "pack_density": 0.60, "n_default": 32},
}


def box_edge_nm(n_molecules: int, molar_mass: float, density: float) -> float:
    """Edge (nm) of a cube holding n molecules of molar_mass (g/mol) at density (g/cm3)."""
    volume_cm3 = n_molecules * molar_mass / AVOGADRO / density
    return (volume_cm3 * 1e21) ** (1.0 / 3.0)          # 1 cm3 = 1e21 nm3


def packmol_input(n: int, edge_nm: float, seed: int, mol_file: str, out_file: str,
                  tolerance: float = 2.0) -> str:
    """Packmol input. Molecules stay tolerance/2 (Angstrom) away from every face, so atoms of
    neighbouring periodic images are also at least `tolerance` apart."""
    a, b = tolerance / 2.0, edge_nm * 10.0 - tolerance / 2.0
    return (f"tolerance {tolerance}\nseed {seed}\nfiletype xyz\noutput {out_file}\n"
            f"structure {mol_file}\n  number {n}\n"
            f"  inside box {a} {a} {a} {b:.4f} {b:.4f} {b:.4f}\nend structure\n")


def pack_box(symbols: list[str], coords_nm: np.ndarray, n: int, edge_nm: float, seed: int) -> np.ndarray:
    """Place n copies of one molecule at random; returns (n * n_atoms, 3) positions in nm.
    Different seeds give independent starting boxes."""
    with tempfile.TemporaryDirectory() as d:
        lines = [str(len(symbols)), "molecule"]
        lines += [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(symbols, coords_nm * 10)]
        Path(d, "mol.xyz").write_text("\n".join(lines) + "\n")
        inp = packmol_input(n, edge_nm, seed, "mol.xyz", "box.xyz")
        r = subprocess.run(["packmol"], input=inp, text=True, capture_output=True, cwd=d)
        if r.returncode != 0 or "Success!" not in r.stdout:
            raise RuntimeError("Packmol did not converge:\n" + r.stdout[-1500:])
        rows = Path(d, "box.xyz").read_text().splitlines()[2:]
        pos = np.array([[float(v) for v in row.split()[1:4]] for row in rows if row.strip()])
    if len(pos) != n * len(symbols):
        raise RuntimeError(f"expected {n * len(symbols)} atoms, Packmol wrote {len(pos)}")
    return pos / 10.0


def make_molecule(smiles: str):
    """OpenFF molecule with one MMFF-relaxed conformer."""
    from openff.toolkit import Molecule
    mol = Molecule.from_smiles(smiles)
    mol.generate_conformers(n_conformers=1)
    return mol


def parametrise(mol, n: int, positions_nm: np.ndarray, edge_nm: float | None,
                force_field: str = FORCE_FIELD, cutoff_nm: float | None = None):
    """OpenMM (topology, system) for n copies of mol with OpenFF Sage.

    edge_nm=None gives one molecule in vacuum without cutoffs (gas phase for the heat of
    vaporisation). cutoff_nm overrides the force field's 0.9 nm cutoff; that is only for
    boxes too small for 0.9 nm and must not be used for reported results.
    """
    from openff.toolkit import ForceField, Topology
    from openff.units import unit as u

    ff = ForceField(force_field)
    if cutoff_nm is not None:
        ff["vdW"].cutoff = u.Quantity(cutoff_nm, "nanometer")
        ff["Electrostatics"].cutoff = u.Quantity(cutoff_nm, "nanometer")
    top = Topology.from_molecules([mol] * n)
    if edge_nm is not None:
        top.box_vectors = np.eye(3) * edge_nm * u.nanometer
    inter = ff.create_interchange(top)
    inter.positions = u.Quantity(positions_nm, "nanometer")
    # combine_nonbonded_forces=True: one NonbondedForce (PME + LJ), the fastest on CPU
    return inter.to_openmm_topology(), inter.to_openmm_system(combine_nonbonded_forces=True)


def package_version(name: str) -> str:
    """Installed version from Python metadata, else from the conda records of this env
    (openff-forcefields and packmol carry no Python metadata)."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        for f in Path(sys.prefix, "conda-meta").glob(f"{name}-*.json"):
            rec = json.loads(f.read_text())
            if rec["name"] == name:
                return rec["version"]
        return "unknown"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_system(out: Path, topology, system, positions_nm: np.ndarray, meta: dict) -> dict:
    """Write topology.pdb, system.xml, positions.npy and meta.json (with hashes)."""
    import openmm
    from openmm import app, unit
    out.mkdir(parents=True, exist_ok=True)
    xml = openmm.XmlSerializer.serialize(system)
    (out / "system.xml").write_text(xml)
    np.save(out / "positions.npy", positions_nm)
    with open(out / "topology.pdb", "w") as f:
        app.PDBFile.writeFile(topology, positions_nm * unit.nanometer, f, keepIds=True)
    meta = {**meta, "system_xml_sha256": sha256_text(xml), "n_atoms": system.getNumParticles()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def read_system(d: Path):
    """(topology, system, positions_nm, meta); refuses a system.xml that changed since build."""
    import openmm
    from openmm import app
    xml = (d / "system.xml").read_text()
    meta = json.loads((d / "meta.json").read_text())
    if sha256_text(xml) != meta["system_xml_sha256"]:
        raise ValueError(f"{d}/system.xml does not match the hash in meta.json")
    pdb = app.PDBFile(str(d / "topology.pdb"))
    return pdb.topology, openmm.XmlSerializer.deserialize(xml), np.load(d / "positions.npy"), meta
