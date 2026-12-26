"""Stability check of the cations that were not in the 20% sample (DECISIONS_LOG row 3).

Row 3 extends the check to all cations if any sampled cation is unstable; train_053 g10 was
(70 meV lower after following the instability). For each label file whose cation has no
stability check, this script repeats the singlet SCF (for the starting orbitals), then the
cation SCF, stability loop and gradient with the same code as the production labels.

Usage (repo root on ChemCompute or the AWS worker, after production has finished):
    export OPENBLAS_NUM_THREADS=1
    python scripts/check_cations.py --machine chemcompute --threads 4 >> cations.log 2>&1

Order: test, held-out, validation, train (the sets that decide the comparison come first).
Files are updated in place and in one move; the earlier cation record is kept under
"cation_before_check". A checked file is skipped, so the same command resumes a stopped run.
A cation that cannot be converged to a stable solution quarantines its geometry.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_dft_labels import environment  # noqa: E402

from mlipft.dft_label import build_molecule, converge, label_state, make_scf  # noqa: E402

E_TOL = 1e-6    # Eh; repeated singlet must reproduce the stored label


def recheck(rec: dict) -> dict:
    """Return the record with a stability-checked cation (see module docstring)."""
    out = {**rec, "states": dict(rec["states"])}
    old = rec["states"]["cation"]
    try:
        mf, _ = converge(make_scf(build_molecule(rec["symbols"], rec["positions_A"], 0, 1)))
        if abs(mf.e_tot - rec["states"]["singlet"]["energy_Eh"]) > E_TOL:
            raise RuntimeError(f"singlet not reproduced: {mf.e_tot} Eh")
        new = label_state(rec["symbols"], rec["positions_A"], "cation", mf.mo_coeff, check_stability=True)
        new.pop("_mo_coeff")
        out["states"]["cation"] = new
        out["cation_before_check"] = old
    except Exception as exc:  # recorded with its reason, never dropped
        out.update(status="quarantined", reason=f"cation check: {type(exc).__name__}: {exc}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dft", type=Path, default=Path("data/dft"))
    ap.add_argument("--splits", nargs="+", default=["test", "heldout_scaffold", "val", "train"])
    ap.add_argument("--machine", required=True)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    from pyscf import lib
    if args.threads:
        lib.num_threads(args.threads)
    env = environment(args.machine)
    print(json.dumps(env), flush=True)
    for split in args.splits:
        for path in sorted((args.dft / split).glob("*.json"), key=lambda p: json.loads(p.read_text())["order"]):
            rec = json.loads(path.read_text())
            if rec["status"] != "ok" or rec["states"]["cation"]["stability_checked"]:
                continue
            t0 = time.perf_counter()
            new = recheck(rec)
            new["cation_check"] = {"environment": env, "wall_s": round(time.perf_counter() - t0, 1),
                                   "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(new))
            tmp.rename(path)
            if new["status"] != "ok":
                with open(args.dft / "quarantine.jsonl", "a") as fh:
                    fh.write(json.dumps({k: new[k] for k in ("mol_id", "geom_id", "split", "reason")}) + "\n")
                print(f"{split} {path.stem}: {new['reason']}", flush=True)
                continue
            c, old = new["states"]["cation"], new["cation_before_check"]
            print(f"{split} {path.stem}: stability {c['stability_rounds']}  change "
                  f"{(c['energy_eV'] - old['energy_eV']) * 1000:.3f} meV  {new['cation_check']['wall_s']} s", flush=True)


if __name__ == "__main__":
    main()
