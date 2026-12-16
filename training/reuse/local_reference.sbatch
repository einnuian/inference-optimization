#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-local-native
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
reference=${1:?Supply the 24-question run}
panel=${2:?Supply the development panel}
out=${3:?Supply a private output path}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_local_reference test_matched_calls test_full_grid
exec "$python" -B -m training.reuse.local_reference --root "$root" --reference "$reference" \
    --study "$panel" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
