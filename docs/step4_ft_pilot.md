# Step 4: fine-tuning speed pilot (laptop)

Gate (DECISIONS_LOG row 4, fixed 2026-12-17): a foundation model enters the learning curves
only if one fine-tuning epoch over 1,000 structures takes at most 1 h on the laptop, with
peak RAM at most 6 GB. Protocol and settings: row 14 (fixed before these runs).

Stand-in labels: Project 1 GFN2-xTB energies and forces of the same geometries. They are
for timing only; no accuracy from these runs is reported.

Total time: about 1 h of attention, mostly waiting (each MACE run about 5 to 15 min; UMA unknown).

## 0. Before starting

- Laptop plugged in, Windows power mode "Best performance", D: drive attached.
- Close the browser and other heavy apps; WSL can see only 7.6 GB.
- Nothing else heavy in WSL (the DFT runs on ChemCompute and AWS are not affected).
- `free -h` should show at least 6.5 GB available.

## 1. Code, tests, protocol commit (env mace-cs)

```bash
cd ~/mlip-finetune-oled
git status                      # should be clean
tar -xzf $D/step4.tar.gz        # adds 7 files, updates .gitignore (keeps models out of git)
conda activate mace-cs
python -m pytest -q tests/test_ft_timing.py          # expect: 13 passed
python $D/insert_row14.py                            # appends row 14 to docs/DECISIONS_LOG.md
git add .gitignore mlipft/ft_timing.py scripts/make_timing_data.py scripts/time_command.py \
        scripts/summarise_timing.py scripts/check_state_inputs.py tests/test_ft_timing.py \
        docs/step4_ft_pilot.md docs/DECISIONS_LOG.md
git commit -m "Fine-tuning speed pilot: code, tests and protocol (row 14), before the runs"
git push
```

Committing before the runs puts the protocol in the history ahead of the results.

## 2. Stand-in data and model file

```bash
python scripts/make_timing_data.py --p1 ~/mace-cs/data/splits --out runs/ft_timing/data
# expect: train 99 structures, val 12; pilot 99 structures, 2847 atoms; full 999 structures, 30144 atoms
sha256sum ~/.cache/mace/MACE-omol-0-extra-large-1024.model
# expect: 9b64b4fd5153ca578c694abc57806d8111050de6ff652e695c9b525bc4d36469
python scripts/check_state_inputs.py --backend mace --model ~/.cache/mace/MACE-omol-0-extra-large-1024.model
# expect: 4 x PASS (base model; about 1 min)
```

## 3. Run A: MACE-OMOL-0, float32, batch 4 (production candidate)

```bash
export OMP_NUM_THREADS=8
R=runs/ft_timing/omol_f32_b4
mkdir -p $R && cd $R
python ../../../scripts/time_command.py --out time.json --timeline mem.csv --max-gb 6.0 -- \
  mace_run_train --name omol_f32_b4 --seed 0 --device cpu --default_dtype float32 \
  --foundation_model ~/.cache/mace/MACE-omol-0-extra-large-1024.model \
  --train_file ../data/mace/train.xyz --valid_file ../data/mace/val.xyz \
  --energy_key REF_energy --forces_key REF_forces \
  --total_charge_key total_charge --total_spin_key total_spin \
  --E0s average --batch_size 4 --valid_batch_size 4 --max_num_epochs 1 \
  --lr 1e-4 --eval_interval 1 --num_workers 0 > run.log 2>&1
cd ~/mlip-finetune-oled
```

To watch it, in a second WSL terminal: `tail -f ~/mlip-finetune-oled/runs/ft_timing/omol_f32_b4/run.log`
and `free -h`. The last line of run.log should read `Done`. Then:

```bash
python scripts/summarise_timing.py --tool mace --label omol_f32_b4 --batch_size 4 \
  --steps $R/results/omol_f32_b4_run-0_train.txt --time $R/time.json --atoms runs/ft_timing/data/atoms.json
python scripts/check_state_inputs.py --backend mace --model $R/omol_f32_b4.model
```

If the run is killed or peak RAM is above 6 GB: repeat with `batch 2` (label `omol_f32_b2`),
then `batch 1`, as row 14 says.

## 4. Run B: MACE-OMOL-0, float64, batch 1 (reference: cost of double precision)

Same as step 3 with `R=runs/ft_timing/omol_f64_b1`, `--name omol_f64_b1`,
`--default_dtype float64`, `--batch_size 1 --valid_batch_size 1`, and in the two follow-up
commands `--label omol_f64_b1 --batch_size 1` and the matching paths.

## 5. Run C: UMA-S (env uma)

fairchem's data script reads its templates from the fairchem source tree, so check out
the configs of the installed version once:

```bash
conda activate uma
mkdir -p ~/src && cd ~/src
git clone --depth 1 --branch fairchem_core-2.26.0 --filter=blob:none --sparse \
  https://github.com/facebookresearch/fairchem.git
cd fairchem && git sparse-checkout set configs/uma/finetune src/fairchem/core/scripts
python src/fairchem/core/scripts/create_uma_finetune_dataset.py \
  --train-dir ~/mlip-finetune-oled/runs/ft_timing/data/uma/train \
  --val-dir ~/mlip-finetune-oled/runs/ft_timing/data/uma/val \
  --uma-task omol --regression-tasks ef --base-model uma-s-1p2p1 \
  --output-dir ~/mlip-finetune-oled/runs/ft_timing/uma_data --num-workers 1
cd ~/mlip-finetune-oled
python scripts/check_state_inputs.py --backend uma --model uma-s-1p2p1     # base model, expect 4 x PASS
export OMP_NUM_THREADS=8
R=runs/ft_timing/uma_s_b4
mkdir -p $R
python scripts/time_command.py --out $R/time.json --timeline $R/mem.csv --max-gb 6.0 -- \
  fairchem -c runs/ft_timing/uma_data/uma_sm_finetune_template.yaml \
  job.device_type=CPU job.run_dir=$R/fairchem '~job.logger' \
  batch_size=4 epochs=1 runner.train_eval_unit.print_every=1 \
  evaluate_every_n_steps=100000 checkpoint_every_n_steps=100000 > $R/uma.log 2>&1
python scripts/summarise_timing.py --tool uma --label uma_s_b4 --batch_size 4 \
  --steps $R/uma.log --time $R/time.json --atoms runs/ft_timing/data/atoms.json
python scripts/check_state_inputs.py --backend uma \
  --model $(find $R -name inference_ckpt.pt -path '*final*')
```

If fairchem fails on CPU, keep `uma.log`: a failure is a result (UMA then stays zero-shot,
as the brief says).

## 6. Send back

The printed lines of each `summarise_timing.py` and `check_state_inputs.py`, or just commit
the small records (`.gitignore` keeps models, checkpoints and the stand-in labels out):

```bash
git add runs/ft_timing && git commit -m "Fine-tuning speed pilot: laptop results" && git push
```

Then delete the checkpoints (about 1.2 GB per run): `rm -r runs/ft_timing/*/checkpoints`.
