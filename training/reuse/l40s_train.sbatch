#!/usr/bin/env bash
#SBATCH --partition=burst
#SBATCH --account=edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=14-00:00:00
#SBATCH --time-min=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
set -euo pipefail
umask 077
: "${T:?}" "${P:?}" "${HPML_REVISION:?}"
export PYTHONPATH="$T/sources/deepspec:$T/sources/speculators/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$P/cache/$1/triton" TORCHINDUCTOR_CACHE_DIR="$P/cache/$1/inductor"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
exec "$T/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.l40s_train "$1" --root "$T" --base "$P"
