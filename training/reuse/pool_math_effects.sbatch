#!/bin/bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --job-name=hpml-pool-summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=00:35:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
test "$#" = 5
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" TOKENIZERS_PARALLELISM=false
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_pool_transfer test_pool_math_effects test_pool_gpu test_pool_tree
exec "$python" -B -m training.reuse.pool_math_effects --grids "$1" --runs "$2" --original "$3" \
    --array "$4" --out "$5/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
