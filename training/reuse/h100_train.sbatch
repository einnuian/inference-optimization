#!/bin/bash
#SBATCH --job-name=hpml-compact
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=ins050
#SBATCH --constraint=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=11:55:00
#SBATCH --time-min=01:00:00
#SBATCH --signal=B:USR1@480
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
inputs=${HPML_INPUTS:-$HOME/hpml-data/l40s-20261213/inputs}
method=${1:?Supply compact, dspark, dflash or dspine}
out=${2:?Specify a dedicated absolute output directory}
mode=${3:?Choose --fresh or --resume}
until=${4:?Specify an absolute final step}
reference=()
if [[ "$method" == compact ]]; then
    test "$#" = 4
else
    test "$#" = 5
    reference=(--reference "$5")
fi
[[ "$mode" == --fresh || "$mode" == --resume ]]
if (( ${SLURM_RESTART_COUNT:-0} > 0 )); then mode=--resume; fi
if [[ "$mode" == --resume ]]; then
    test -s "$out/latest.json" || { echo "Missing explicit restart at $out" >&2; exit 2; }
else
    [[ ! -e "$out" && ! -L "$out" ]] || { echo "Fresh run path already exists" >&2; exit 2; }
fi
case "$(hostname -s)" in
    ins048) gpu=H100-PCIe ;;
    ins050) gpu=H100 ;;
    *) echo "Unknown H100 host" >&2; exit 2 ;;
esac
[[ ${TMPDIR:-} == /local/slurm-job-* && -O "$TMPDIR" && ! -L "$TMPDIR" ]]
work=$(mktemp -d "$TMPDIR/hpml-train.XXXXXXXX")
python="$root/envs/baselines-torch291-cu126/bin/python"
export REUSE_COMMIT=${PWD##*/} HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
[[ $REUSE_COMMIT =~ ^[a-f0-9]{40}$ ]]
export HF_HOME="$work/hf" HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "$SLURM_JOB_ID $method $mode $out $REUSE_COMMIT $(hostname) $(date -Is)"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
"$python" -B -m training.reuse.stage_teacher "$root" "$work/root"
mkdir -m 700 "$work/inputs"
cp -- "$inputs"/{manifest.json,tokens.bin,index-4096.npy,counts.npy} "$work/inputs/"
exec "$python" -B -u -m training.reuse.h100_train --root "$work/root" --inputs "$work/inputs" \
    --gpu "$gpu" --method "$method" --out "$out" "$mode" --until "$until" "${reference[@]}"
