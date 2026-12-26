# Step 6: training pipeline

Protocol: DECISIONS_LOG row 23. Everything here runs in the env `mace-cs`, from the repo root.

| File | What it does |
|---|---|
| `mlipft/dataset.py`, `scripts/build_dataset.py` | checks every DFT label and writes the sets |
| `mlipft/arms.py` | starting networks, reference energies, frozen layers, MACE export |
| `mlipft/training.py`, `scripts/train_arm.py` | the one training loop: two stages, early stopping, resume |
| `mlipft/evaluation.py`, `scripts/evaluate_arm.py` | errors, IE and S-T gaps, physical checks |
| `scripts/check_cations.py` | stability check of the remaining cations (row 24; runs where PySCF is) |

## Code test on the laptop (about 30 min, mostly waiting; not results)

```bash
export OMP_NUM_THREADS=8
P1_REPO=~/mace-cs python -m pytest -q tests/test_dataset.py tests/test_training.py tests/test_train_arm.py
python scripts/build_dataset.py --dev      # expect: used 95, quarantined 0; train 228, val 57 structures

T="--data runs/dev/data --out runs/dev/ft"
S="--max_steps 40 --stage_one_max 30 --eval_every 15"
python scripts/train_arm.py --arm scratch --n_geoms 76 $T $S
python scripts/train_arm.py --arm inhouse --n_geoms 76 --p1_run ~/mace-cs/runs/builtin_L1_s0 $T $S
python scripts/time_command.py --out runs/dev/time.json --max-gb 6.0 -- \
  python scripts/train_arm.py --arm naive --n_geoms 76 $T $S
for a in scratch inhouse naive; do python scripts/evaluate_arm.py runs/dev/ft/${a}_n76_s0 --data runs/dev/data; done
```

Before the naive run: close Windows programs until Task Manager shows at least 8 GB available.
Expected for `naive`: validation energy error falls from about 13 to 8 meV/atom, RAM stays
below 6 GB, all checks PASS. The other two arms are barely trained after 40 steps; their errors
are large and mean nothing.

## Real runs, once all labels are merged and row 24 is complete

```bash
python scripts/build_dataset.py            # stops if a label or a cation check is missing
python scripts/train_arm.py --arm naive --n_geoms 333 --seed 0      # same command continues a stopped run
python scripts/evaluate_arm.py runs/ft/naive_n333_s0                # validation only
```

`--final` (test and held-out sets) only after every run is finished.
