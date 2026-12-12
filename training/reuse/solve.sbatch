#!/bin/bash
#SBATCH --job-name=hpml-solve
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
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
n=${2:?Number of development questions}
study=${3:?Path to the overlap receipt}
scratch=${4:-}
suffix=${5:-}
if (( $# > 5 )); then exit 2; fi
case "$suffix" in ""|8192|32768) ;; *) exit 2 ;; esac
case "$n" in 4|8|16|32) ;; *) exit 2;; esac
test -s "$study/panel.json"
dev="$root/envs/baselines-torch291-cu126/bin/python"
"$dev" -B -m unittest discover -s tests -p 'test_math_summary.py'
"$dev" -B -m unittest discover -s tests -p 'test_task_cost.py'
"$dev" -B -m unittest discover -s tests -p 'test_static_qwen.py'
args=(--gpu "$gpu" --root "$root" --study "$study" --count "$n")
# Separate interpreters release engine storage between methods. The
# serial and parallel vLLM arms share a runtime. The controlled arm
# keeps all drafters resident and reverses each randomized method order.
function run_controlled_math() {
    local more=()
    if [[ -n "$scratch" ]]; then more+=(--compact "$scratch"); fi
    if [[ -n "$suffix" ]]; then more+=(--suffix-ids "$suffix"); fi
    PYTORCH_ALLOC_CONF=expandable_segments:True "$dev" -B -u -m training.reuse.complete_math \
        "${args[@]}" --out "$out/controlled" "${more[@]}"
}
function run_native_math() {
    "$python" -B -u -m training.reuse.serving "${args[@]}" --method "$1" --out "$out"
}
# Separate native arms keep inference outside the model startup interval.
failed=0
run_native_math target || failed=1
run_native_math dspark || failed=1
run_controlled_math || failed=1
run_native_math dflash-author || failed=1
if ((failed)); then exit 1; fi
run_native_math compare
"$dev" -B -m training.reuse.math_summary "$out" > "$out/totals.csv"
"$dev" -B -m training.reuse.task_cost "$out" > "$out/task-cost.csv"
echo "Scored all development batches"
