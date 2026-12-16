#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-local-pairs
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
reference=${1:?Select the original 24-question study}
panel=${2:?Select the frozen development panel}
match=${3:?Select the matched Compact directory}
chains=${4:?Select the six CPU shards}
out=${5:?Select a private output directory}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_matched_calls test_matched_pairs test_leaf_report
exec "$python" -B -m training.reuse.matched_pairs --root "$root" --reference "$reference" \
    --study "$panel" --match "$match" --chains "$chains" \
    --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
