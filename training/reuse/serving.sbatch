#!/bin/bash
#SBATCH --job-name=hpml-native
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:44:00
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
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD" TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TRITON_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-native-XXXXX")"
trap 'rm -rf -- "$TRITON_CACHE_DIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TRITON_CACHE_DIR/inductor"
export VLLM_CACHE_ROOT="$TRITON_CACHE_DIR/vllm"
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
out="$root/research-reuse-dec12/runs/$REUSE_COMMIT/$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
python="$root/../envs/hspec-cu129-py313/bin/python"
export PATH="$(dirname "$python"):$PATH"
echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_serving.py'
shift
failed=0
for method in target dspark dflash-author; do
    "$python" -B -u -m training.reuse.serving --method "$method" --root "$root" \
        --gpu "$gpu" --out "$out" "$@" || failed=1
done
if ((failed)); then exit 1; fi
"$python" -B -u -m training.reuse.serving --method compare --root "$root" --gpu "$gpu" --out "$out" "$@"
