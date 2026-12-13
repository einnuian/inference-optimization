#!/bin/bash
#SBATCH --job-name=hpml-verify-time
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --time=00:27:00
#SBATCH --time-min=00:15:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    *) echo "Unexpected GPU for development" >&2; exit 2 ;;
esac
test -n "${CUDA_VISIBLE_DEVICES:-}"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR=$(mktemp -d "$TMPDIR/hpml-verify.XXXXXXXX")
export REUSE_COMMIT=$(basename "$PWD")
out="$root/research-reuse-dec12/verification/$REUSE_COMMIT/$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
python="$root/envs/baselines-torch291-cu126/bin/python"
echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
PYTHONPATH=.:tests "$python" -B -m unittest test_projection_group test_static_qwen test_ordered test_verify_requests
case "${1:-}" in
    "") module=training.reuse.verify_latency ;;
    --requests) module=training.reuse.verify_requests ;;
    *) exit 2 ;;
esac
exec "$python" -B -m "$module" --root "$root" --out "$out" --gpu "$gpu"
