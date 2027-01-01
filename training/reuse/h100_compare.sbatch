#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-compact-quality
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --gres=gpu:1
#SBATCH --time=00:50:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:?Specify the Qwen and validation root}
private=${HPML_VERIFIED_ROOT:?Specify a private source and output root}
run=${1:?Supply the completed H100 Compact run}
match=${2:?Supply the earlier Compact run}
branch=${3:?Supply the final earlier group panel}
states=${4:?Supply the frozen trajectory split}
test "$#" = 4
export REUSE_COMMIT=${PWD##*/}
[[ "$REUSE_COMMIT" =~ ^[a-f0-9]{40}$ && "$PWD" -ef "$private/source/$REUSE_COMMIT" ]]
test -s "$run/trained.json"
test -s "$run/fixed-23380.pt"
test -s "$match/fixed-4608.pt"
test -s "$branch/members.json"
test -s "$states/inputs.json"
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    *) echo "Select a development GPU" >&2; exit 2 ;;
esac
[[ ${TMPDIR:-} == /local/slurm-job-* && -O "$TMPDIR" && ! -L "$TMPDIR" ]]
work=$(mktemp -d "$TMPDIR/hpml-context.XXXXXXXX")
python="$root/envs/baselines-torch291-cu126/bin/python"
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$work/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
out="$private/runs/$REUSE_COMMIT/context-$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
[[ ! -e "$out" && ! -L "$out" ]]
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_h100_candidate test_h100_context test_h100_compare
"$python" -B -S training/reuse/stage_teacher.py "$root" "$work/inputs"
"$python" -B -u -m training.reuse.h100_compare --root "$work/inputs" --run "$run" --match "$match" \
    --branch "$branch" --states "$states" --gpu "$gpu" --out "$out"
