#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-rank31-cpu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=01:30:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
ref=${1:?Supply the original A6000 run}
panel=${2:?Supply the screened math questions}
grids=${3:?Supply the 24 proposal tables}
out=${4:?Select a private destination}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=${PWD##*/}
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_rank31 test_rank31_cpu test_route_inputs test_ranking_bounds
exec "$python" -B -m training.reuse.rank31_cpu math --root "$root" --reference "$ref" \
    --study "$panel" --grids "$grids" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
