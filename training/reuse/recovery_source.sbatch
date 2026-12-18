#!/bin/bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --job-name=hpml-train-sources
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
test "$#" = 3
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" TOKENIZERS_PARALLELISM=false
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_committed_grid test_recovery_source test_recovery_value test_recovery_loss
exec "$python" -B -m training.reuse.recovery_source --states "$1" --grids "$2" \
    --out "$3/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
