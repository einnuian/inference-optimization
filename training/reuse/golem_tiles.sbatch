#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-golem-tiles
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --time=03:00:00
set -euo pipefail
umask 077

usage() {
    echo "Usage: sbatch training/reuse/golem_tiles.sbatch {4|24} PANEL" >&2
    echo "       sbatch training/reuse/golem_tiles.sbatch --private-attention 4 PANEL" >&2
    echo "       sbatch training/reuse/golem_tiles.sbatch --private-attention 24 PANEL PILOT_DIR" >&2
    echo "       sbatch training/reuse/golem_tiles.sbatch --wide 4 PANEL" >&2
    echo "       sbatch training/reuse/golem_tiles.sbatch --wide 24 PANEL PILOT_DIR" >&2
    exit 2
}

mode=tiles
if [[ ${1:-} == --private-attention ]]; then
    mode=private-attention
    shift
elif [[ ${1:-} == --wide ]]; then
    mode=wide
    shift
fi
[[ ( ${1:-} == 4 || ${1:-} == 24 ) && -n ${2:-} ]] || usage
count=$1
panel=$2
if [[ $mode != tiles && $count == 24 ]]; then
    [[ $# == 3 && -n ${3:-} ]] || usage
else
    [[ $# == 2 ]] || usage
fi
if [[ ${SLURM_GPUS_ON_NODE:-1} != 1 || ! ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[[:xdigit:]-]+)$ ]]; then
    echo "Allocate one visible GPU." >&2
    exit 2
fi
device=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)
case "$device" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    *) echo "Select an A6000, L40 or L40S." >&2; exit 2 ;;
esac

private=${HPML_VERIFIED_ROOT:?Select a private directory containing source and runs}
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export REUSE_COMMIT=${PWD##*/}
[[ $REUSE_COMMIT =~ ^[a-f0-9]{40}$ ]]
test "$PWD" -ef "$private/source/$REUSE_COMMIT"
test -s "$panel/panel.json"
sha256sum --check --quiet release.sha256
out="$private/runs/$REUSE_COMMIT/$mode-$count-$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
[[ ! -e $out && ! -L $out ]]
[[ $TMPDIR == /local/slurm-job-* && -O $TMPDIR && ! -L $TMPDIR ]]
work=$(mktemp -d "$TMPDIR/hpml-golem-tiles.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export CUDA_CACHE_PATH="$work/cuda" PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=".:tests" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1

echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
tests=(test_stage_teacher test_packet_checks test_packet_decode
       test_interleaved_matmul test_tile_pairs test_tile_graph test_golem_tiles)
module=training.reuse.golem_tiles
args=(measure --root "$work/inputs" --study "$panel" --count "$count" --gpu "$gpu" --out "$out")
if [[ $mode != tiles ]]; then
    module=training.reuse.golem_private
    if [[ $mode == wide ]]; then
        args+=(--wide)
        tests+=(test_wide_graph test_private_checks test_private_launcher test_private_lockstep)
    else
        tests+=(test_private_graph test_private_qwen test_private_checks test_private_launcher
                test_private_kernels test_private_lockstep)
    fi
    if [[ $count == 24 ]]; then
        test -s "$3/complete.json"
        args+=(--pilot "$3")
    fi
fi
OMP_NUM_THREADS=1 "$python" -B -m unittest "${tests[@]}"
"$python" -B -S training/reuse/stage_teacher.py "$root" "$work/inputs"
"$python" -B -m "$module" "${args[@]}"
