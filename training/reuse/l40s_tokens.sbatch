#!/usr/bin/env bash
#SBATCH --job-name=hpml-tokens
#SBATCH --partition=short
#SBATCH --account=edu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
: "${T:?}" "${P:?}" "${SRC:?}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_XET_NUM_CONCURRENT_RANGE_GETS=4
export HF_HOME="$T/../cache/huggingface" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$T/envs/generated-screen-py313:$T/sources/deepspec"
py="$T/../envs/hspec-cu129-py313/bin/python"
exec "$py" -B -m training.reuse.l40s_tokens --workers "$SLURM_CPUS_PER_TASK" --root "$T" --base "$P" --source "$SRC"
