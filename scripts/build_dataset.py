"""Check the DFT labels and write the sets every arm trains and is scored on.

Usage (repo root, env mace-cs; a few seconds):
    python scripts/build_dataset.py --dev      # code test on the training labels present so far
    python scripts/build_dataset.py            # final: all four splits must be complete

Final mode writes data/labels/{train,val,test,heldout_scaffold}.xyz and manifest.json
(counts, quarantine and flag lists, SHA-256 of every file). It stops with an error if a label
is missing or if the cation stability rule (DECISIONS_LOG row 3) is not satisfied.
--dev writes runs/dev/data/{train,val}.xyz, both cut from the training labels.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ase.io import read, write  # noqa: E402

from mlipft.dataset import build_split, cation_rule, dev_split  # noqa: E402

SPLITS = ("train", "val", "test", "heldout_scaffold")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selection", type=Path, default=Path("data/selection"))
    ap.add_argument("--dft", type=Path, default=Path("data/dft"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dev", action="store_true", help="code test on partial training labels")
    args = ap.parse_args()
    out = args.out or Path("runs/dev/data" if args.dev else "data/labels")

    sets, reports = {}, {}
    for split in ("train",) if args.dev else SPLITS:
        sel = read(args.selection / f"{split}.extxyz", index=":")
        sets[split], reports[split] = build_split(sel, args.dft / split)
        r = reports[split]
        print(f"{split:17s} used {len(r['used']):3d}  missing {len(r['missing']):3d}  "
              f"quarantined {len(r['quarantined'])}  flagged {len(r['flags'])}  "
              f"cations checked {len(r['cations_checked'])}, unstable {len(r['cations_unstable'])}")
        for key, why in r["quarantined"].items():
            print(f"    QUARANTINED {key}: {'; '.join(why)}")

    rule = cation_rule(reports)
    if not rule["satisfied"]:
        print(f"ROW 3: unstable cations {rule['unstable']}; {rule['n_unchecked']} cations still unchecked")
    if not args.dev:
        missing = sum(len(r["missing"]) for r in reports.values())
        if missing or not rule["satisfied"]:
            sys.exit(f"not written: {missing} labels missing, cation rule satisfied: {rule['satisfied']}")
        mols = {s: {f.info["mol_id"] for f in fr} for s, fr in sets.items()}
        for a in SPLITS:
            for b in SPLITS:
                if a < b and mols[a] & mols[b]:
                    sys.exit(f"molecules shared by {a} and {b}: {sorted(mols[a] & mols[b])}")
    else:
        sets["train"], sets["val"] = dev_split(sets["train"])

    out.mkdir(parents=True, exist_ok=True)
    manifest = {"dev": args.dev, "cation_rule": rule, "reports": reports, "sets": {}}
    for split, frames in sets.items():
        path = out / f"{split}.xyz"
        write(path, frames, format="extxyz")
        manifest["sets"][split] = {"structures": len(frames), "sha256": sha256(path),
                                   "molecules": len({f.info["mol_id"] for f in frames})}
        print(f"wrote {path}: {len(frames)} structures, {manifest['sets'][split]['molecules']} molecules")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
