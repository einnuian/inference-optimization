#!/bin/bash
#SBATCH --job-name=hpml-dspine-h100
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=ins048
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --time-min=00:58:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
plan=${1:?Supply the original Compact update receipt}
out=${2:?Supply a private output parent}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True REUSE_COMMIT=${PWD##*/}
echo "Local DSpine $REUSE_COMMIT, job $SLURM_JOB_ID on $(hostname) at $(date -Iseconds)"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
exec "$python" -B -u -m training.reuse.spine_round1 --root "$root" --plan "$plan" \
    --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID"
