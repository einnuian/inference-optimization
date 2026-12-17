#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
export HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_ROOT/cache/huggingface" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$HPML_ROOT/envs/team-peagle-cu124-py310/bin/python" "$HPML_TRAIN_ROOT/control/job_worker.py" --root "$HPML_TRAIN_ROOT" --lane cpu --idle-seconds 60
