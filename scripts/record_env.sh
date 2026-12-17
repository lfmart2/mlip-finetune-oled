#!/usr/bin/env bash
# Record the software and hardware environment of this machine into env/.
# Run from the repository root:  bash scripts/record_env.sh
# Each output file is plain text, so a diff shows what changed between runs.
set -euo pipefail

out="env/$(hostname)"          # one folder per machine (laptop, AWS worker, ...)
mkdir -p "$out"

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$out/recorded_at.txt"   # when this record was made (UTC)
uname -a                     > "$out/uname.txt"           # kernel and OS
lscpu                        > "$out/lscpu.txt"           # CPU model, cores, threads
free -h                      > "$out/memory.txt"          # RAM visible to this system

# Conda environments used in this project: exact package versions.
source "$(conda info --base)/etc/profile.d/conda.sh"
for env in mace-cs uma; do
    if conda env list | grep -qE "^${env}[[:space:]]"; then
        conda env export -n "$env" --no-builds | grep -v "^prefix:" > "$out/conda_${env}.yml"   # drop the local path line
        conda run -n "$env" python -m pip freeze  > "$out/pip_${env}.txt"
    else
        echo "conda env '$env' not found on this machine" > "$out/conda_${env}.MISSING"
    fi
done

echo "Environment recorded in $out/"
ls -1 "$out"
