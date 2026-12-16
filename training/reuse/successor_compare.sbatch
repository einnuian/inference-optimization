#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-next
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
states=${1:?Supply the verified greedy trajectories}
grids=${2:?Supply the Compact proposal tables}
out=${3:?Select a private destination}
case "${4:-primary}" in
    primary) module=successor_compare ;;
    controls) module=successor_controls ;;
    *) exit 2 ;;
esac
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=${PWD##*/}
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_successor test_successor_compare test_successor_controls test_calibration test_mtp_tree test_route_inputs
exec "$python" -B -m "training.reuse.$module" compact --root "$root" --states "$states" \
    --grids "$grids" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
