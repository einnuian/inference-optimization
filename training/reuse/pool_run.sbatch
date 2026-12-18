#!/bin/bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --job-name=hpml-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=02:30:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
[[ "$#" == 5 || "$#" == 6 ]]
shard=$4
if [[ "$shard" == array ]];then shard=${SLURM_ARRAY_TASK_ID:?Missing array index};fi
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" TOKENIZERS_PARALLELISM=false
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_pool_tree test_pool_replay test_pool_codes test_committed_grid test_recovery_value
exec "$python" -B -m training.reuse.pool_run --root "$root" --states "$1" --grids "$2" \
    --match "$3" --shard "$shard" --design "${6:-pool64-v1}" \
    --out "$5/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
