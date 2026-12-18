#!/bin/bash
#SBATCH --job-name=hpml-expA-four
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:1
#SBATCH --constraint=A6000
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --time-min=03:00:00
#SBATCH --signal=B:USR1@420
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
out=${1:?Supply the experiment output parent}
export HPML_TRAIN_ROOT="$root"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True REUSE_COMMIT=${PWD##*/}
echo "Experiment A $REUSE_COMMIT, job $SLURM_JOB_ID on $(hostname) at $(date -Iseconds)"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
exec "$root/envs/baselines-torch291-cu126/bin/python" -B -u -m training.reuse.experiment_a \
    --root "$root" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID"
