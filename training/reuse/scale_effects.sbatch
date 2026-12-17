#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-scale-sum
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
ref=${1:?Supply the original math run}
transfer=${2:?Supply the mixed CPU reference}
grids=${3:?Select the proposal directory}
out=${4:?Select a private destination}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
echo "SCALE $REUSE_COMMIT on $(hostname) at $(date -Iseconds)"
OMP_NUM_THREADS=1 "$python" -B -m unittest test_scale_grid test_scale_effects test_ranking_bounds
exec "$python" -B -m training.reuse.scale_effects --root "$root" --reference "$ref" \
    --transfer "$transfer" --grids "$grids" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
