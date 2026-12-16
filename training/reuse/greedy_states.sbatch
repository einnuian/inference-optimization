#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-greedy
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
out=${1:?Use one private output folder for input selection and all shards}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONNOUSERSITE=1 PYTHONPATH=".:tests"
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
args=()
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    test -s "$out/inputs.json"
    args+=(--shard "$SLURM_ARRAY_TASK_ID")
else
    "$python" -B -m unittest test_greedy_states test_ranking_probe
fi
exec "$python" -B -m training.reuse.greedy_states --root "$root" --out "$out" "${args[@]}"
