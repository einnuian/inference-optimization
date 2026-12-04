#!/usr/bin/env bash
#SBATCH --job-name=hpml-training-runtime
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
export HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export UV_CACHE_DIR="$HPML_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$HPML_TRAIN_ROOT/envs/python"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
HPML_UV="$HPML_ROOT/envs/uv-bootstrap/bin/uv"
"$HPML_UV" python install 3.12.12
HPML_PYTHON=$("$HPML_UV" python find --managed-python 3.12.12)
bash "$HPML_TRAIN_ROOT/control/training/setup_baseline_runtime.sh" "$HPML_TRAIN_ROOT" "$HPML_PYTHON"
