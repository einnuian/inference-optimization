#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-scale
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=16
#SBATCH --mem=56G
#SBATCH --constraint=mem1024
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
ref=${1:?Supply the original math run}
transfer=${2:?Supply the mixed CPU reference}
out=${3:?Select a private destination}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
echo "SCALE $REUSE_COMMIT on $(hostname) at $(date -Iseconds)"
OMP_NUM_THREADS=1 "$python" -B -m unittest test_scale_grid test_full_grid
exec "$python" -B -m training.reuse.scale_grid --root "$root" --reference "$ref" \
    --transfer "$transfer" --out "$out/$REUSE_COMMIT/${SLURM_ARRAY_JOB_ID:?Run as an array}" \
    --part "${SLURM_ARRAY_TASK_ID:?Run as an array}"
