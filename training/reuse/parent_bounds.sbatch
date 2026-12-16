#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-parent
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --constraint=mem1024
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
states=${1:?Select the frozen Qwen captures}
out=${2:?Select a private output directory}
match=${3:?Select the matched Compact run}
extra=()
if [[ $# == 4 ]]; then extra+=(--dense "$4"); elif [[ $# != 3 ]]; then exit 2; fi
python="$root/envs/baselines-torch291-cu126/bin/python"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_OFFLINE=1
export REUSE_COMMIT=${PWD##*/}
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_parent_bounds test_committed_grid test_depth_pairs
exec "$python" -B -u -m training.reuse.parent_bounds --root "$root" --states "$states" \
    --out "$out/$REUSE_COMMIT/$SLURM_ARRAY_JOB_ID" --match "$match" \
    --part "${SLURM_ARRAY_TASK_ID:?Use four array tasks}" "${extra[@]}"
