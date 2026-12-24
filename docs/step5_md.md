# Step 5: MD boxes, OpenFF baseline and MLIP timing (laptop)

Protocol and pass rules: DECISIONS_LOG row 18. All commands run from `~/mlip-finetune-oled`.
The DFT runs on ChemCompute and AWS are not affected.

| Part | What | Your time | Machine time |
|---|---|---|---|
| A | environment, tests, protocol commit | 15 min | 5 min |
| B | MACE-OMOL-0 check and MD timing | 10 min | about 30 min |
| C | OpenFF toluene, 3 boxes | 5 min | about 10–15 h at the cloud test's speed |
| D | OpenFF mCP host, 3 boxes | 5 min | about 17–27 h at the cloud test's speed |

Do B before C and D: a timing is only valid when nothing else uses the CPU.

## A. Environment, tests, protocol

```bash
cd ~/mlip-finetune-oled && git status          # should be clean
tar -xzf $D/step5.tar.gz
conda create -y -n md -c conda-forge python=3.12 openmm=8.6.1 openff-toolkit-base=0.19.1 \
  openff-interchange-base=0.5.5 openff-forcefields=2026.11.0 openff-nagl-base=0.6.1 \
  openff-nagl-models=2026.09.0 rdkit packmol mdtraj pymbar-core pytest      # about 2.5 GB
conda activate md
python -m pytest -q tests/test_md_systems.py tests/test_md_analysis.py     # expect 20 passed
conda env export > env/HPFernando/conda_md.yml
conda activate mace-cs
pip install --no-deps openmm==8.6.1 openmmml==1.9      # --no-deps: nothing else in mace-cs changes
python -m pytest -q tests/test_ft_timing.py            # mace-cs still works
pip freeze > env/HPFernando/pip_mace-cs.txt
python $D/insert_row15_in_order.py     # row 15 was never committed; needs row15.md in $D
python $D/insert_row18.py              # needs row18.md in $D
git add .gitignore mlipft/md_*.py scripts/md_*.py tests/test_md_*.py docs env/HPFernando
git commit -m "Step 5: MD boxes, OpenFF baseline, MLIP timing: code, tests, protocol (row 18), before the runs"
git push
```

If pytest reports a missing `packmol` skip, the `md` environment is not active.

## B. MLIP check and timing

Plugged in, "Best performance", heavy Windows apps closed, at least 11 GB free in Task Manager.
`free -h` must show about 11 GB total in WSL (the Step 4 setting). The 16-molecule box needs about 7.5 GB.

```bash
conda activate md
python scripts/md_build.py --system toluene --gas --out runs/md/toluene_gas
for x in "8 0.5" "16 0.65"; do set -- $x
  python scripts/md_build.py --system toluene --n $1 --density 0.862 --cutoff-nm $2 --out runs/md/timing_toluene_n$1
  python scripts/md_classical.py --dir runs/md/timing_toluene_n$1 --protocol relax
done

conda activate mace-cs
export OMP_NUM_THREADS=8
MODEL=~/.cache/mace/MACE-omol-0-extra-large-1024.model
python scripts/md_mlip_timing.py --check runs/md/toluene_gas --model $MODEL --out runs/md_timing/check.json
# expect 4 x PASS
for n in 8 16; do
  python scripts/time_command.py --out runs/md_timing/time_n$n.json --max-gb 10 -- \
    python scripts/md_mlip_timing.py --box runs/md/timing_toluene_n$n --model $MODEL --steps 20 \
    --out runs/md_timing/n$n.json
done
```

Send me the `ps/day` and `peak RAM` lines. Only if the 16-molecule box reaches 10 ps/day do we try 32
(expect about 13 GB, so it will not fit in WSL's 11 GB without a new decision).

## C. OpenFF toluene

Each command prints ns/day after every stage. If it is interrupted, rerun the same command: it
continues at the first unfinished stage (production is cut into 0.5 ns pieces).

```bash
conda activate md
python scripts/md_classical.py --dir runs/md/toluene_gas --protocol gas --ns 20          # minutes
for s in 1 2 3; do
  python scripts/md_build.py --system toluene --n 100 --seed $s --out runs/md/toluene_n100_s$s
  python scripts/md_classical.py --dir runs/md/toluene_n100_s$s --protocol liquid --ns 5 --seed $s
done
python scripts/md_analyse.py --boxes runs/md/toluene_n100_s{1,2,3} --gas runs/md/toluene_gas \
  --out runs/md/toluene_classical.json
```

To resume, rerun only the `md_classical.py` line of the box that stopped, not `md_build.py`.

## D. OpenFF mCP host

```bash
for s in 1 2 3; do
  python scripts/md_build.py --system mcp --seed $s --out runs/md/mcp_n32_s$s
  python scripts/md_classical.py --dir runs/md/mcp_n32_s$s --protocol host --ns 5 --seed $s
done
python scripts/md_analyse.py --boxes runs/md/mcp_n32_s{1,2,3} --out runs/md/mcp_classical.json
```

## Commit the small records

```bash
git add runs/md runs/md_timing && git status        # no .dcd files in the list
git commit -m "Step 5: MLIP MD timing and OpenFF baseline records" && git push
```

## What the numbers mean

- `g` is the statistical inefficiency: about one in every `g` samples is independent.
- `boxes agree: False` means the runs are too short or trapped. For the host this is a real
  possibility at 300 K; report it, do not hide it by averaging.
- OpenFF host density is a model prediction. There is no reference for mCP here, so later
  comparisons with it are model against model.
