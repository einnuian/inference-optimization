#!/bin/bash
#SBATCH --job-name=hpml-pilot-cpu
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --constraint=mem512
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
mode=${1:?Pass prefix, overlap or detached}
anchors=${2:?Pass the sampling cap}
features=${3:?Pass the validation folder}
sampler=${4:-matched}
if (( $# > 5 )); then exit 2; fi
extra=()
suffix=""
if [[ -n ${5:-} ]]; then
    case "$mode-$anchors-$sampler-$5" in
        prefix-64-matched-aligned|prefix-64-matched-same-row|prefix-64-matched-adapter) extra=(--continuation "$5") ;;
        prefix-512-matched-same-row|prefix-512-matched-adapter) extra=(--continuation "$5") ;;
        prefix-64-matched-gate-context|prefix-64-matched-gate-token) extra=(--gate "${5#gate-}") ;;
        prefix-64-matched-seed-4[34]|prefix-512-matched-seed-4[34]) extra=(--init-seed "${5#seed-}") ;;
        prefix-64-matched-same-row-seed-4[34]|prefix-64-matched-adapter-seed-4[34])
            extra=(--continuation "${5%-seed-*}" --init-seed "${5##*-}") ;;
        *) echo "Unknown training control" >&2; exit 2 ;;
    esac
    suffix="-$5"
fi
case "$mode-$anchors-$sampler" in
    prefix-64-matched|prefix-64-spread|prefix-512-matched|overlap-64-matched|overlap-512-matched|overlap-512-assistant|detached-64-matched|detached-512-matched) ;;
    *) echo "Unknown early training comparison" >&2; exit 2 ;;
esac
out="$root/research-reuse-dec12/pilot/$REUSE_COMMIT/$mode-$sampler-$anchors$suffix"
sha256sum --check --quiet release.sha256
echo "CPU development only. Source $REUSE_COMMIT on $(hostname)"
lscpu | grep -E '^(Model name|CPU.s.|NUMA node.s.)' | head -5
PYTHONPATH=.:tests "$python" -B -m unittest test_compact test_overlap test_overlap_selection test_early_training \
    test_spacing test_continuation test_gated test_gate_training test_initialization
exec "$python" -B -u -m training.reuse.train --root "$root" --gpu cpu --out "$out" \
    --mode "$mode" --anchors "$anchors" --sampler "$sampler" --features "$features" --limit 256 "${extra[@]}"
