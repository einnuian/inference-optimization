#!/bin/bash
#SBATCH --job-name=hpml-updates-inputs
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --constraint=mem1024
#SBATCH --time=00:55:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
match=${1:?Supply the original two-pass Compact folder}
out=${2:?Supply a private destination}
python="$root/envs/baselines-torch291-cu126/bin/python"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests"
export REUSE_COMMIT=${PWD##*/}
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_update_inputs test_update_frequency test_matched_round1 test_h100_compact
exec "$python" -B -u -m training.reuse.update_inputs --root "$root" --match "$match" \
    --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
