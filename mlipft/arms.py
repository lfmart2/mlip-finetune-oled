"""The models compared in Project 2, behind one interface.

    arm        starting weights                                   trained
    zeroshot   MACE-OMOL-0                                        nothing (offset only)
    naive      MACE-OMOL-0                                        all weights
    frozen     MACE-OMOL-0                                        all but the lower layers
    inhouse    Project 1 Built-in model, same seed (GFN2-xTB)     all weights
    scratch    random (Project 1 Built-in architecture)           all weights

MACE and MACE-OMOL-0 are other people's work (mace-torch, ACEsuit); the Built-in
architecture is MACE's own charge/spin embedding, as configured in lfmart2/mace-cs v1.0.

Energy = network(positions, elements, charge, spin) + offset(elements, state)
The offset is one energy per element and, for the Project 1 architecture, one constant per
state (singlet = 0). It is fitted by least squares on the training subset before training and
never changes afterwards:
    from scratch     offset fitted to the labels themselves (as in Project 1)
    pretrained       offset fitted to (label - prediction of the network alone), so the
                     network's own knowledge is kept and only the level-of-theory shift is removed
Total energies are 10^4 eV, where float32 resolves only 1-4 meV. The offset is therefore
kept in float64 and the network only handles the remaining tens to hundreds of eV.

Functions:
    fit_offset           least squares on element counts and state
    Potential            network + offset
    builtin_network      Project 1 Built-in network
    load_omol, load_inhouse, new_scratch    starting networks
    freeze_lower_layers  for the frozen arm
    export_mace          one MACE file with the offset inside, for ASE and OpenMM-ML
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch

from mace import data as mace_data  # mace before e3nn.o3
from mace import modules
from mace.modules.models import ScaleShiftMACE
from mace.tools import torch_geometric
from mace.tools.utils import AtomicNumberTable

# isort: split
from e3nn import o3

ARMS = ("zeroshot", "naive", "frozen", "inhouse", "scratch")
STATE_INDEX = {(0, 1): 0, (1, 2): 1, (0, 3): 2}    # (charge, multiplicity) -> singlet, cation, triplet
# MACE-OMOL-0 already knows charge and spin: only element energies are refitted (the brief's "E0
# refit"). Its few very wrong cations would otherwise shift the constant of every cation. The
# Project 1 form (element energies + state constants) stays for the Project 1 architecture.
OFFSET_MODE = {"zeroshot": "element", "naive": "element", "frozen": "element",
               "inhouse": "state", "scratch": "state"}
ELEMENTS = (1, 6, 7, 8, 9, 16)
OMOL_SHA256 = "9b64b4fd5153ca578c694abc57806d8111050de6ff652e695c9b525bc4d36469"
FROZEN_PREFIXES = ("node_embedding.", "joint_embedding.", "interactions.0.", "products.0.")

# Project 1 Built-in settings (lfmart2/mace-cs v1.0, models/factory.py)
BUILTIN = {"channels": 64, "max_L": 1, "num_interactions": 2, "r_max": 5.0, "num_bessel": 8,
           "num_polynomial_cutoff": 5, "max_ell": 3, "correlation": 3, "MLP_irreps": "16x0e",
           "radial_MLP": [64, 64, 64]}
BUILTIN_EMBEDDING = {
    "total_charge": {"type": "categorical", "per": "graph", "num_classes": 3, "emb_dim": 16, "offset": 1},
    "total_spin": {"type": "categorical", "per": "graph", "num_classes": 4, "emb_dim": 16},
}


def state_of(atoms) -> int:
    return STATE_INDEX[(int(atoms.info["total_charge"]), int(atoms.info["total_spin"]))]


def element_counts(frames) -> np.ndarray:
    """[n_structures, 6] number of atoms of H, C, N, O, F, S; other elements are an error."""
    for f in frames:
        if not set(f.numbers.tolist()) <= set(ELEMENTS):
            raise ValueError(f"element outside {ELEMENTS} in {f.get_chemical_formula()}")
    return np.array([[(f.numbers == z).sum() for z in ELEMENTS] for f in frames], dtype=float)


def fit_offset(frames, targets, mode: str = "state") -> dict:
    """Least-squares fit of targets (eV per structure) = sum of element energies + state constant.

    mode "state": element energies and one constant for cation and triplet (singlet 0).
    mode "element": element energies only (the brief's zero-shot 'E0 refit'; it cannot change
    IE or S-T gaps, because the three states of a geometry have the same elements)."""
    a = element_counts(frames)
    states = np.array([state_of(f) for f in frames])
    if mode == "state":
        a = np.hstack([a, (states[:, None] == np.array([1, 2])).astype(float)])
    elif mode != "element":
        raise ValueError(f"mode {mode}")
    unseen = [z for z, col in zip(ELEMENTS, a.T) if not col.any()]
    coef, _, rank, _ = np.linalg.lstsq(a, np.asarray(targets, dtype=float), rcond=None)
    constants = [0.0, *coef[6:].tolist()] if mode == "state" else [0.0, 0.0, 0.0]
    return {"mode": mode, "element": coef[:6].tolist(), "state": constants, "rank": int(rank),
            "columns": int(a.shape[1]), "elements_not_in_training": unseen}


def offset_energy(offset: dict, frames) -> np.ndarray:
    """Offset of each structure in eV (float64)."""
    return element_counts(frames) @ np.array(offset["element"]) \
        + np.array(offset["state"])[[state_of(f) for f in frames]]


class Potential:
    """A MACE network whose own per-element energies are zero, plus a fitted offset."""

    def __init__(self, network: torch.nn.Module, offset: dict | None = None):
        self.network = network
        self.offset = offset or {"mode": "none", "element": [0.0] * 6, "state": [0.0] * 3}
        self.z_table = AtomicNumberTable([int(z) for z in network.atomic_numbers])
        self.r_max = float(network.r_max)

    @property
    def dtype(self) -> torch.dtype:
        return next(self.network.parameters()).dtype

    def graphs(self, frames) -> list:
        """ase.Atoms -> MACE graphs (neighbour lists within r_max, element one-hot, charge, spin).
        The network gets charge and spin only from here; a missing key is an error rather
        than MACE's silent default of a neutral singlet."""
        previous = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        try:
            spec = mace_data.KeySpecification.from_defaults()
            out = []
            for f in frames:
                state_of(f)     # KeyError if charge/spin are missing or not one of the three states
                out.append(mace_data.AtomicData.from_config(
                    mace_data.config_from_atoms(f, key_specification=spec),
                    z_table=self.z_table, cutoff=self.r_max))
            return out
        finally:
            torch.set_default_dtype(previous)

    def run(self, graphs: list, training: bool = False):
        """Network energies [n] (offset not included), forces [atoms, 3] and atom counts."""
        batch = torch_geometric.batch.Batch.from_data_list(graphs)
        out = self.network(batch.to_dict(), training=training, compute_force=True)
        return out["energy"], out["forces"], batch.ptr[1:] - batch.ptr[:-1]

    def predict(self, frames, batch_size: int = 4, graphs: list | None = None):
        """Total energies [n] in eV (float64) and a list of force arrays in eV/A."""
        graphs = graphs if graphs is not None else self.graphs(frames)
        self.network.eval()
        e, f = [], []
        for i in range(0, len(graphs), batch_size):
            energy, forces, n = self.run(graphs[i:i + batch_size])
            e.append(energy.detach().double().numpy())
            f += [x.numpy() for x in torch.split(forces.detach().double(), n.tolist())]
        return np.concatenate(e) + offset_energy(self.offset, frames), f


def _zero_atomic_energies(network) -> np.ndarray:
    """Set MACE's per-element energies to zero and return them for our six elements, so that
    they are added once, in float64, by the offset."""
    e0 = network.atomic_energies_fn.atomic_energies
    z = [int(x) for x in network.atomic_numbers]
    table = e0.detach().double().reshape(-1, len(z))[0].numpy().copy()
    network.atomic_energies_fn.atomic_energies = torch.zeros_like(e0)
    return np.array([table[z.index(x)] for x in ELEMENTS])


def load_omol(path: Path, dtype=torch.float32):
    """MACE-OMOL-0 network and its original per-element energies (kept for the record)."""
    network = torch.load(path, map_location="cpu", weights_only=False)
    e0 = _zero_atomic_energies(network)
    return network.to(dtype), e0


def builtin_network(avg_num_neighbors: float, scale: float, shift: float, cfg: dict = BUILTIN,
                    dtype=torch.float32) -> torch.nn.Module:
    """Project 1 Built-in architecture; random weights from the current torch seed."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        hidden = f"{cfg['channels']}x0e" + (f"+{cfg['channels']}x1o" if cfg["max_L"] >= 1 else "")
        block = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
        return ScaleShiftMACE(
            r_max=cfg["r_max"], num_bessel=cfg["num_bessel"],
            num_polynomial_cutoff=cfg["num_polynomial_cutoff"], max_ell=cfg["max_ell"],
            interaction_cls=block, interaction_cls_first=block,
            num_interactions=cfg["num_interactions"], num_elements=len(ELEMENTS),
            hidden_irreps=o3.Irreps(hidden), MLP_irreps=o3.Irreps(cfg["MLP_irreps"]),
            atomic_energies=np.zeros(len(ELEMENTS)), avg_num_neighbors=avg_num_neighbors,
            atomic_numbers=list(ELEMENTS), correlation=cfg["correlation"],
            gate=torch.nn.functional.silu, radial_MLP=list(cfg["radial_MLP"]),
            atomic_inter_scale=scale, atomic_inter_shift=shift,
            embedding_specs=copy.deepcopy(BUILTIN_EMBEDDING), use_embedding_readout=False)
    finally:
        torch.set_default_dtype(previous)


def load_inhouse(run_dir: Path, dtype=torch.float32):
    """Project 1 Built-in network with its trained weights, from <run_dir>/config.json and
    best_model.pt. Its xTB energy offset is returned but not used: a new one is fitted."""
    config = json.loads((Path(run_dir) / "config.json").read_text())
    if config["args"]["model"] != "builtin":
        raise ValueError(f"{run_dir} holds model {config['args']['model']}, not builtin")
    differ = {k: config["model_config"][k] for k in BUILTIN if config["model_config"][k] != BUILTIN[k]}
    if differ or tuple(config["stats"]["z_list"]) != ELEMENTS:
        raise ValueError(f"{run_dir}: model settings differ from the Project 1 study: {differ}")
    stats, mode = config["stats"], config["args"].get("offset", "molecule")
    network = builtin_network(stats["avg_num_neighbors"], stats["force_rms"], stats["shift"][mode], dtype=dtype)
    weights = torch.load(Path(run_dir) / "best_model.pt", map_location="cpu", weights_only=False)
    network.load_state_dict({k.removeprefix("backbone."): v for k, v in weights.items()
                             if k.startswith("backbone.")})     # strict: a missing key is an error
    return network, stats["offsets"][mode], config["args"]["seed"]


def new_scratch(frames, seed: int, dtype=torch.float32) -> torch.nn.Module:
    """Untrained Built-in network. As in Project 1, the output scale is the RMS force of the
    training subset and the neighbour count its mean; the shift is 0 because the offset is
    fitted to the labels first."""
    rms = float(np.sqrt(np.mean(np.concatenate([f.arrays["REF_forces"].ravel() for f in frames]) ** 2)))
    pairs = sum(int((f.get_all_distances() < BUILTIN["r_max"]).sum()) - len(f) for f in frames)
    torch.manual_seed(seed)
    return builtin_network(pairs / sum(len(f) for f in frames), rms, 0.0, dtype=dtype)


def freeze_lower_layers(network) -> list[str]:
    """Keep the embeddings and the first interaction and product blocks at their pretrained
    values. Returns the names of the frozen parameters."""
    frozen = []
    for name, p in network.named_parameters():
        if name.startswith(FROZEN_PREFIXES):
            p.requires_grad_(False)
            frozen.append(name)
    if not frozen:
        raise ValueError("no parameter matched FROZEN_PREFIXES")
    return frozen


def export_mace(potential: Potential, path: Path) -> None:
    """Write one ordinary MACE model file with the fitted element energies inside, for
    MACECalculator and OpenMM-ML. The state constants cannot be stored in it: they are zero
    for the singlet (the state used in MD) and never change forces, but IE and S-T gaps must
    be taken from Potential, not from this file."""
    network = copy.deepcopy(potential.network).double()
    for p in network.parameters():
        p.requires_grad_(True)
    e0 = network.atomic_energies_fn.atomic_energies.clone()
    z = [int(x) for x in network.atomic_numbers]
    for x, value in zip(ELEMENTS, potential.offset["element"]):
        e0.reshape(-1, len(z))[0, z.index(x)] = value
    network.atomic_energies_fn.atomic_energies = e0
    torch.save(network, path)
