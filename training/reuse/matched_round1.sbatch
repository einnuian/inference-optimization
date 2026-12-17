#!/bin/bash
#SBATCH --job-name=hpml-compact-h100
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:30:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@240
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
: "${COMPACT_OUT:?Set COMPACT_OUT to a new directory for the two-pass run}" "${REUSE_COMMIT:?}"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="$root/envs/baselines-torch291-cu126/bin/python"
echo "HPML job $SLURM_JOB_ID on $(hostname) at $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
exec "$py" -B -u -m training.reuse.train --root "$root" --out "$COMPACT_OUT" \
    --gpu H100-PCIe --match-round1 --mode prefix --limit 4608
