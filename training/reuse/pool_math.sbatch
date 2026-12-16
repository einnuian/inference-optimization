#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-pool-math
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
original=${1:?Supply the original 24-question run}
panel=${2:?Supply the frozen development panel}
match=${3:?Select the matched Compact run}
grids=${4:?Select the original math tables}
out=${5:?Select a private destination}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
echo "REPLAY $REUSE_COMMIT on $(hostname) at $(date -Iseconds)"
OMP_NUM_THREADS=1 "$python" -B -m unittest test_full_grid test_committed_grid test_long_spine test_pool_transfer test_pool_gpu test_pool_codes
exec "$python" -B -m training.reuse.pool_math --root "$root" --reference "$original" \
    --match "$match" --study "$panel" --grids "$grids" --out "$out/$REUSE_COMMIT/$SLURM_ARRAY_JOB_ID" --shard "${SLURM_ARRAY_TASK_ID:?Run as a CPU array}"
