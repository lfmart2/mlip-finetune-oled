"""Fit reference energies to zero-shot predictions and score them like every other arm.

Usage (repo root, env mace-cs, after predict_foundation.py; a few seconds):
    python scripts/score_foundation.py                 # validation set
    python scripts/score_foundation.py --final         # test and held-out sets too

For each learning-curve size the element energies are fitted on the training subset (label minus
prediction), exactly as for zero-shot MACE-OMOL-0 (DECISIONS_LOG row 23). They cannot change
forces, IE or S-T gaps. Writes runs/ft/uma_zeroshot_n<N>_s0/eval_val.json or eval_final.json.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from ase.io import read  # noqa: E402

from mlipft.arms import fit_offset, offset_energy  # noqa: E402
from mlipft.evaluation import score  # noqa: E402


def load(split: str, data: Path, pred: Path):
    """Labelled structures with their predictions; both must come from the same file version and
    be in the same order."""
    path = data / f"{split}.xyz"
    meta = json.loads((pred / f"{split}.json").read_text())
    if meta["data_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"{split}: predictions were made for another version of the labels")
    frames, z = read(path, index=":"), np.load(pred / f"{split}.npz")
    if z["keys"].tolist() != [f"{a.info['mol_id']}_g{a.info['geom_id']}_{a.info['state']}" for a in frames]:
        raise ValueError(f"{split}: structures differ from the predictions")
    return frames, z["energies"], np.split(z["forces"], np.cumsum(z["n_atoms"])[:-1]), meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/labels"))
    ap.add_argument("--pred", type=Path, default=Path("runs/uma"))
    ap.add_argument("--out", type=Path, default=Path("runs/ft"))
    ap.add_argument("--name", default="uma_zeroshot")
    ap.add_argument("--n_geoms", type=int, nargs="+", default=[17, 33, 67, 133, 333])
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    train, e_train, _, _ = load("train", args.data, args.pred)
    labels = np.array([f.info["REF_energy"] for f in train])
    splits = ("val", "test", "heldout_scaffold") if args.final else ("val",)
    sets = {s: load(s, args.data, args.pred) for s in splits}
    for n in args.n_geoms:
        idx = [i for i, f in enumerate(train) if f.info["order"] < n]
        offset = fit_offset([train[i] for i in idx], (labels - e_train)[idx], "element")
        out = {"n_geoms": n, "offset": offset, "sets": {}, "energies_eV": {}}
        for s, (frames, e, f, meta) in sets.items():
            total = e + offset_energy(offset, frames)
            r = out["sets"][s] = score(frames, total, f)
            out["model"] = {k: meta[k] for k in ("model", "versions")}
            out["energies_eV"][s] = {f"{a.info['mol_id']}_g{a.info['geom_id']}_{a.info['state']}": float(x)
                                     for a, x in zip(frames, total)}
            a, g = r["errors"]["all"], r["gaps_all"]
            print(f"n {n:3d}  {s:17s} E {a['E_mae_meV_per_atom']:.2f} meV/atom  F {a['F_mae_meV_A']:.1f} meV/A  "
                  f"IE {g['IE']['mae_meV']:.0f} meV  S-T {g['ST']['mae_meV']:.0f} meV")
        run = args.out / f"{args.name}_n{n}_s0"
        run.mkdir(parents=True, exist_ok=True)
        (run / f"eval_{'final' if args.final else 'val'}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
