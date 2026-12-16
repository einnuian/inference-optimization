#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-common
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --constraint=mem1024
#SBATCH --time=00:45:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
reference=${1:?Select the recorded reference}
chains=${2:?Supply the six local model shards}
out=${3:?Supply the private output path}
extra=()
if [[ $# == 4 ]]; then
    extra=(--native "${4:?Supply the reference evaluator run}")
elif [[ $# != 3 ]]; then
    exit 2
fi
python="$root/envs/baselines-torch291-cu126/bin/python"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests"
export REUSE_COMMIT=${PWD##*/}
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_anchor_probe test_anchor_inputs test_local_reference test_matched_pairs
exec "$python" -B -u -m training.reuse.anchor_inputs --reference "$reference" --chains "$chains" \
    --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}" "${extra[@]}"
