#!/bin/bash
#SBATCH --job-name=hpml-compact
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:30:00
#SBATCH --time-min=01:00:00
#SBATCH --signal=B:USR1@240
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
gpu=${1:?Pass A6000, L40 or L40S}
case "$gpu" in A6000|L40|L40S) ;; *) exit 2;; esac
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
mode=${2:?Pass prefix or uniform}
limit=${3:?Pass 256 or 2304}
case "$mode" in prefix|uniform) ;; *) exit 2;; esac
case "$limit" in 256|2304) ;; *) exit 2;; esac
out="$root/research-reuse-dec12/training/$REUSE_COMMIT/$gpu-$mode-$limit"
python="$root/envs/baselines-torch291-cu126/bin/python"
echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_compact.py'
exec "$python" -B -u -m training.reuse.train --root "$root" --gpu "$gpu" --out "$out" \
     --mode "$mode" --limit "$limit"
