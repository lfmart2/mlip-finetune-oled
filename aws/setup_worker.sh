#!/usr/bin/env bash
# Run ON the EC2 worker, once, after the first SSH login:
#     bash setup_worker.sh 2.13.0 1.5.0      # PySCF and pyscf-dispersion versions of ChemCompute
# Installs Miniforge and a "dft" env with the same PySCF versions as ChemCompute, clones the
# repo and runs the unit tests. Same versions = the cross-check can demand 1e-8 Eh agreement.
set -euo pipefail
PYSCF_VERSION="${1:?give the ChemCompute PySCF version, e.g. 2.13.0}"
DISP_VERSION="${2:?give the ChemCompute pyscf-dispersion version}"

if [ ! -d "$HOME/miniforge3" ]; then      # skip if a previous attempt already installed it
  curl -sL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
fi
set --        # clear the script's arguments: a sourced "activate" would otherwise receive them
set +u        # conda's activation scripts use unset variables
source "$HOME/miniforge3/bin/activate"
conda env list | grep -q "^dft " || conda create -y -q -n dft python=3.11
conda activate dft
pip install -q "pyscf==$PYSCF_VERSION" "pyscf-dispersion==$DISP_VERSION" ase pytest

[ -d "$HOME/mlip-finetune-oled" ] || git clone -q https://github.com/lfmart2/mlip-finetune-oled.git "$HOME/mlip-finetune-oled"
cd "$HOME/mlip-finetune-oled"
export OPENBLAS_NUM_THREADS=1
python -m pytest tests -q
lscpu | grep -E "Model name|^CPU\(s\)"
python -c "import pyscf; print('pyscf', pyscf.__version__)"
