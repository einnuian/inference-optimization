#!/bin/bash
#SBATCH --job-name=hpml-static
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:55:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
gpu=${1:?Pass A6000, L40, L40S or auto with a non-H100 constraint}
if [[ $gpu == auto ]]; then
    case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
        "NVIDIA RTX A6000") gpu=A6000 ;;
        "NVIDIA L40") gpu=L40 ;;
        "NVIDIA L40S") gpu=L40S ;;
        *) echo "Unexpected GPU for development" >&2; exit 2 ;;
    esac
fi
case "$gpu" in A6000|L40|L40S) ;; *) exit 2;; esac
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-graph-XXXXX")"
trap 'rm -rf -- "$TRITON_CACHE_DIR"' EXIT
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
out="$root/research-reuse-dec12/runs/$REUSE_COMMIT/$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
python="$root/envs/baselines-torch291-cu126/bin/python"
echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_static_qwen.py'
shift
"$python" -B -u -m training.reuse.controlled --root "$root" --gpu "$gpu" --out "$out" "$@"
