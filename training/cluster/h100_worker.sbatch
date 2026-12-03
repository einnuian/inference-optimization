#!/usr/bin/env bash
#SBATCH --job-name=hpml-h100-training
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180

set -euo pipefail
umask 077
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
export HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_ROOT/cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HPML_BOOTSTRAP_PYTHON="$HPML_ROOT/envs/team-peagle-cu124-py310/bin/python"
mkdir -p "$HPML_TRAIN_ROOT/qualification/$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader > "$HPML_TRAIN_ROOT/qualification/$SLURM_JOB_ID/nvidia-smi.csv"
"$HPML_BOOTSTRAP_PYTHON" "$HPML_TRAIN_ROOT/control/bootstrap_teacher.py" --root "$HPML_TRAIN_ROOT"
exec "$HPML_BOOTSTRAP_PYTHON" "$HPML_TRAIN_ROOT/control/job_worker.py" --root "$HPML_TRAIN_ROOT" --idle-seconds 1800
