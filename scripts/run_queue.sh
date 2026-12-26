#!/usr/bin/env bash
# All training runs of DECISIONS_LOG row 23, one after another. Env mace-cs, repo root:
#     nohup bash scripts/run_queue.sh > runs/queue.log 2>&1 &
# DRY=1 bash scripts/run_queue.sh prints the runs without starting them.
# Finished runs are skipped and interrupted runs continue, so the same command resumes the queue.
# A failed run is reported and the queue goes on; it is tried again when the queue is restarted.
# Each run is stopped above 6 GB of RAM and is then scored on the validation set only.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
P1="${P1:-$HOME/mace-cs/runs}"
[ -n "$DRY" ] || [ -f data/labels/manifest.json ] || { echo "no data/labels: run scripts/build_dataset.py first"; exit 1; }

run() {   # run <arm> <geometries> <seed>
  local dir="runs/ft/$1_n$2_s$3" extra=""
  [ "$1" = inhouse ] && extra="--p1_run $P1/builtin_L1_s$3"
  if [ -f "$dir/eval_val.json" ]; then echo "skip $dir (complete)"; return; fi
  echo "=== $(date '+%F %T') $dir"
  [ -n "$DRY" ] && return
  mkdir -p "$dir"
  python scripts/time_command.py --out "$dir/time.json" --max-gb 6.0 -- \
    python scripts/train_arm.py --arm "$1" --n_geoms "$2" --seed "$3" $extra
  [ -f "$dir/result.json" ] || { echo "FAILED $dir"; return; }
  python scripts/evaluate_arm.py "$dir" || echo "CHECK FAILED $dir"
}

# seed 0 of every size first (a complete learning curve early), then the other seeds
for n in 17 33 67 133 333; do
  for arm in zeroshot scratch inhouse naive; do run $arm $n 0; done
done
for seed in 1 2; do
  for n in 67 333; do
    for arm in scratch inhouse naive; do run $arm $n $seed; done
  done
done
for seed in 0 1 2; do run frozen 333 $seed; done
echo "=== $(date '+%F %T') queue finished"
