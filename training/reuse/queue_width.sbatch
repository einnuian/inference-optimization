#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-width
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
set -euo pipefail
umask 077
phase=${1:?Pass prepare for a CPU check, measure for a GPU run or verify for a CPU replay}
study=${2:?Supply the frozen GSM8K study}
private=${HPML_VERIFIED_ROOT:?Select a private directory containing source and runs}
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
export REUSE_COMMIT=$(basename "$PWD")
test "$PWD" -ef "$private/source/$REUSE_COMMIT"
test -s "$study/panel.json"
sha256sum --check --quiet release.sha256
py="$root/envs/baselines-torch291-cu126/bin/python"
export PYTHONPATH=".:tests" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
args=()
echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
case "$phase" in
    prepare) test "$#" = 2 ;;
    verify)
        test "$#" = 4
        test -s "$4/complete.json"
        args=(--gpu "$3" --out "$4") ;;
    measure)
        test "$#" = 2
        test -n "${CUDA_VISIBLE_DEVICES:-}"
        [[ $TMPDIR == /local/slurm-job-* && -O $TMPDIR && ! -L $TMPDIR ]]
        case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
            "NVIDIA RTX A6000") gpu=A6000 ;;
            "NVIDIA L40") gpu=L40 ;;
            "NVIDIA L40S") gpu=L40S ;;
            "NVIDIA H100 NVL") gpu=H100 ;;
            "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
            *) echo "Unexpected GPU" >&2; exit 2 ;;
        esac
        nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
        out="$private/runs/$REUSE_COMMIT/width-$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
        test ! -e "$out"
        args=(--gpu "$gpu" --out "$out")
        work=$(mktemp -d "$TMPDIR/hpml-width.XXXXXXXX")
        export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
        export CUDA_CACHE_PATH="$work/cuda" PYTORCH_ALLOC_CONF=expandable_segments:True
        "$py" -B -S training/reuse/stage_teacher.py "$root" "$work/inputs" &
        staged=$! ;;
    *) exit 2 ;;
esac
OMP_NUM_THREADS=1 "$py" -B -m unittest test_stage_teacher test_width_switch test_switch_shapes \
    test_packet_checks test_queue_decode test_queue_plan test_queue_results test_queue_panel
if [[ $phase == measure ]]; then
    wait "$staged"
    root="$work/inputs"
fi
exec "$py" -B -m training.reuse.queue_panel "$phase" --root "$root" --study "$study" "${args[@]}"
