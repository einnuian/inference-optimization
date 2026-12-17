#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-grid
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
states=${1:?Select the committed Qwen captures}
out=${2:?Select a private output directory}
match=${3:?Select the matched Compact run}
model=${4:?Select the Compact checkpoint}
extra=()
if [[ -n ${5:-} ]]; then extra+=(--dense "$5"); fi
python="$root/envs/baselines-torch291-cu126/bin/python"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_OFFLINE=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_committed_grid test_leaf_value
exec "$python" -B -m training.reuse.committed_grid --root "$root" --states "$states" --out "$out" \
    --match "$match" --model "$model" --shard "${SLURM_ARRAY_TASK_ID:?Run as a CPU array}" "${extra[@]}"
