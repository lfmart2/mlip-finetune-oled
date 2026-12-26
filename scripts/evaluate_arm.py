"""Score one finished run and check the model physically.

Usage (repo root, env mace-cs):
    python scripts/evaluate_arm.py runs/ft/naive_n67_s0                 # validation set only
    python scripts/evaluate_arm.py runs/ft/naive_n67_s0 --final         # test and held-out too
    python scripts/evaluate_arm.py runs/ft/naive_n333_s0 --export       # also a MACE file for MD

Test and held-out labels are read only with --final. Use it once the training protocol is
committed in DECISIONS_LOG and all runs of the comparison are finished: no setting may be chosen
from these numbers. Writes <run>/eval_val.json or <run>/eval_final.json, with one predicted
energy per structure, so tables can be rebuilt without the model. Exit status 1 if a check fails.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mace  # noqa: E402,F401
import torch  # noqa: E402
from ase.io import read  # noqa: E402

from mlipft import arms  # noqa: E402
from mlipft.evaluation import ase_check, physical_checks, score  # noqa: E402

OMOL = Path("~/.cache/mace/MACE-omol-0-extra-large-1024.model").expanduser()


def load_run(run: Path, omol: Path) -> arms.Potential:
    """Rebuild the trained model from config.json and best.pt; nothing is fitted again."""
    config = json.loads((run / "config.json").read_text())
    if config["arm"] in ("scratch", "inhouse"):
        network = arms.builtin_network(config["avg_num_neighbors"], config["scale"], config["shift"])
    else:
        network, _ = arms.load_omol(omol)
    network.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False))
    return arms.Potential(network, config["offset"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data/labels"))
    ap.add_argument("--omol", type=Path, default=OMOL)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    if not (args.run / "result.json").exists():
        sys.exit(f"{args.run} is not finished (no result.json)")

    pot = load_run(args.run, args.omol)
    out = {"run": str(args.run), "sets": {}, "energies_eV": {}}
    val = read(args.data / "val.xyz", index=":")
    for split in ("val", "test", "heldout_scaffold") if args.final else ("val",):
        frames = val if split == "val" else read(args.data / f"{split}.xyz", index=":")
        e, f = pot.predict(frames)
        s = out["sets"][split] = score(frames, e, f)
        out["energies_eV"][split] = {
            f"{a.info['mol_id']}_g{a.info['geom_id']}_{a.info['state']}": float(x) for a, x in zip(frames, e)}
        a, g = s["errors"]["all"], s["gaps_all"]
        print(f"{split:17s} E {a['E_mae_meV_per_atom']:.2f} meV/atom  F {a['F_mae_meV_A']:.1f} meV/A  "
              f"IE {g['IE']['mae_meV']:.0f} meV  S-T {g['ST']['mae_meV']:.0f} meV")
    checks = physical_checks(pot, val, out["sets"]["val"]["gaps_all"])
    if args.export:
        path = args.run / "model_for_md.model"
        arms.export_mace(pot, path)
        checks["ase_export"] = ase_check(path, pot, val)
        checks["all_pass"] = checks["all_pass"] and checks["ase_export"]["pass"]
    out["checks"] = checks
    name = "eval_final.json" if args.final else "eval_val.json"
    (args.run / name).write_text(json.dumps(out, indent=1) + "\n")
    print("checks: " + "  ".join(f"{k} {'PASS' if v['pass'] else 'FAIL'}"
                                 for k, v in checks.items() if isinstance(v, dict)))
    sys.exit(0 if checks["all_pass"] else 1)


if __name__ == "__main__":
    main()
