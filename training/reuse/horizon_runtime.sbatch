#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-horizon-cpu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --constraint=mem1024
#SBATCH --time=01:30:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
parent=${1:?Supply the parent name}
match=${2:?Locate the matched training run}
features=${3:?Select the frozen features}
pair=${4:?Supply the CPU training pilot directory}
out=${5:?Select a private output directory}
extra=()
if [[ $# == 6 ]]; then extra+=(--dense "$6"); elif [[ $# != 5 ]]; then exit 2; fi
test "${SLURM_GPUS_ON_NODE:-0}" = 0
python="$root/envs/baselines-torch291-cu126/bin/python"
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 REUSE_COMMIT=${PWD##*/} OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_horizon_load test_horizon_graph test_horizon_runtime
exec "$python" -B -u -m training.reuse.horizon_runtime --root "$root" --match "$match" --parent "$parent" \
    --features "$features" --pair "$pair" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}" "${extra[@]}"
