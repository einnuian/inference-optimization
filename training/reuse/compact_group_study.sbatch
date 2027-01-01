#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-compact-group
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

if [[ ( ${1:-} == 4 && $# == 3 && -n ${2:-} && -n ${3:-} ) ||
      ( ${1:-} == 24 && $# == 4 && -n ${2:-} && -n ${3:-} && -n ${4:-} ) ]]; then
    count=$1
    panel=$2
    match=$3
else
    echo "Usage: sbatch training/reuse/compact_group_study.sbatch 4 PANEL MATCH" >&2
    echo "       sbatch training/reuse/compact_group_study.sbatch 24 PANEL MATCH PILOT_DIR" >&2
    exit 2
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
[[ $REUSE_COMMIT =~ ^[a-f0-9]{40}$ ]] || exit 2
test "$PWD" -ef "$private/source/$REUSE_COMMIT"
test -s "$panel/panel.json"
test -s "$match/trained.json"
test -s "$match/fixed-4608.pt"
if [[ $count == 24 ]]; then
    test -s "$4/complete.json"
    test "$4/.." -ef "$private/runs/$REUSE_COMMIT"
fi
sha256sum --check --quiet release.sha256
out="$private/runs/$REUSE_COMMIT/compact-group-$count-$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
if [[ -e $out || -L $out ]]; then
    echo "Select a fresh run directory." >&2
    exit 2
fi
if [[ $TMPDIR != /local/slurm-job-* || ! -d $TMPDIR || ! -O $TMPDIR || -L $TMPDIR ]]; then
    echo "Use private local Slurm scratch." >&2
    exit 2
fi
work=$(mktemp -d "$TMPDIR/hpml-compact-group.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export CUDA_CACHE_PATH="$work/cuda" PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=".:tests" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1

echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT, output $out"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
args=(measure --root "$work/inputs" --study "$panel" --match "$match" --count "$count" --gpu "$gpu" --out "$out")
if [[ $count == 24 ]]; then
    args+=(--pilot "$4")
fi
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$python" -B -m unittest test_stage_teacher test_packet_checks test_packet_decode \
    test_golem_study test_golem_records test_compact_group_dispatch test_compact_group \
    test_compact_group_records test_compact_group_checks test_compact_group_study test_compact_group_launcher
"$python" -B -S training/reuse/stage_teacher.py "$root" "$work/inputs"
"$python" -B -m training.reuse.compact_group_study "${args[@]}"
