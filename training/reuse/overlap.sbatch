#!/bin/bash
#SBATCH --job-name=hpml-overlap
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --time=03:30:00
#SBATCH --time-min=00:22:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
limit=2304
revisit=""
if [[ ${1:-} == --gate ]]; then
    if (( $# != 3 )); then echo "Pass --gate, rule and panel folder" >&2; exit 2; fi
    case "$2" in context|token) ;; *) exit 2 ;; esac
    features=$3
    label="prefix-matched-64-gate-$2"
    args=(--mode prefix --anchors 64 --sampler matched --gate "$2")
elif [[ ${1:-} == --dense-continuation ]]; then
    if (( $# != 3 )); then echo "Pass --dense-continuation, rule and panel folder" >&2; exit 2; fi
    case "$2" in same-row|adapter) ;; *) exit 2 ;; esac
    features=$3
    label="prefix-matched-512-$2"
    args=(--mode prefix --anchors 512 --sampler matched --continuation "$2")
elif [[ ${1:-} == --continuation ]]; then
    if (( $# != 3 )); then echo "Pass --continuation, rule and panel folder" >&2; exit 2; fi
    case "$2" in aligned|same-row|adapter) ;; *) exit 2 ;; esac
    features=$3
    label="prefix-matched-64-$2"
    args=(--mode prefix --anchors 64 --sampler matched --continuation "$2")
elif [[ ${1:-} == --prefix-spread ]]; then
    if (( $# != 2 )); then echo "Pass --prefix-spread and the pinned panel" >&2; exit 2; fi
    features=$2
    label="prefix-spread-64"
    args=(--mode prefix --anchors 64 --sampler spread)
elif [[ ${1:-} == --prefix-512 ]]; then
    if (( $# != 2 )); then echo "Pass --prefix-512 and the pinned panel" >&2; exit 2; fi
    features=$2
    label="prefix-matched-512"
    args=(--mode prefix --anchors 512 --sampler matched)
elif [[ ${1:-} == --dspark-recipe ]]; then
    if (( $# < 2 || $# > 3 )); then echo "Pass --dspark-recipe, panel folder and optional pause update" >&2; exit 2; fi
    limit=360
    features=$2
    label="overlap-assistant-512-deepspec"
    args=(--mode overlap --dspark-recipe --turns-per-update 512 --anchors 512 --sampler assistant)
    if (( $# == 3 )); then
        case "$3" in 4|36|72) args+=(--pause-after "$3") ;; *) exit 2 ;; esac
    fi
elif [[ ${1:-} == --batch ]]; then
    if (( $# != 3 )); then echo "Pass --batch, turns per update and panel folder" >&2; exit 2; fi
    case "$2" in 64|512) ;; *) exit 2 ;; esac
    limit=$((18432 / $2))
    features=$3
    label="overlap-matched-64-b$2"
    args=(--mode overlap --turns-per-update "$2" --anchors 64 --sampler matched)
elif [[ ${1:-} == --capacity ]]; then
    if (( $# != 3 )); then echo "Pass --capacity, panel folder and selection replay" >&2; exit 2; fi
    features=$2
    replay=$3
    record=$(sha256sum < "$replay/complete.json")
    label="depth-${record:0:16}"
    args=(--mode capacity --capacity-replay "$replay")
else
    anchors=${1:?Pass 64, 128, 256 or 512}
    sampler=${2:?Pass matched or assistant}
    features=${3:?Pass the pinned validation folder}
    revisit=${4:-}
    extra=()
    if (( $# > 4 )); then exit 2; fi
    if [[ -n "$revisit" ]]; then
        case "$anchors-$sampler-$revisit" in
            64-matched-fixed|64-matched-redraw|64-matched-cycle) extra=(--revisit "$revisit") ;;
            *) echo "Pass fixed, redraw or cycle with 64 matched starts" >&2; exit 2 ;;
        esac
    fi
    case "$anchors" in 64|128|256|512) ;; *) exit 2 ;; esac
    case "$sampler" in matched|assistant) ;; *) exit 2 ;; esac
    label="overlap-$sampler-$anchors${revisit:+-$revisit}"
    args=(--mode overlap --anchors "$anchors" --sampler "$sampler" "${extra[@]}")
fi
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    "NVIDIA H100 NVL") gpu=H100 ;;
    "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
    *) echo "Unrecognized development card" >&2; exit 2 ;;
esac
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
out="$root/research-reuse-dec12/training/$REUSE_COMMIT/$label"
python="$root/envs/baselines-torch291-cu126/bin/python"
echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_overlap*.py'
if [[ $1 == --gate ]]; then
    PYTHONPATH=".:tests" "$python" -B -m unittest test_gated test_gate_training test_compact test_mtp_tree
elif [[ $1 == --prefix-512 || $1 == --prefix-spread || $1 == --continuation || $1 == --dense-continuation ]]; then
    PYTHONPATH=".:tests" "$python" -B -m unittest test_prefix_coverage test_compact test_early_training test_spacing test_continuation
elif [[ $1 == --dspark-recipe ]]; then
    PYTHONPATH=".:tests" "$python" -B -u tests/check_dspark_updates.py --repo "$root/sources/deepspec" --device cuda
elif [[ $1 == --capacity ]]; then
    PYTHONPATH=".:tests" "$python" -B -m unittest test_capacity test_revisit
elif [[ -n "$revisit" ]]; then
    PYTHONPATH=".:tests" "$python" -B -m unittest test_revisit
fi
if [[ $1 != --prefix-512 && $1 != --prefix-spread && $1 != --continuation && $1 != --dense-continuation && $1 != --gate ]]; then
    PYTHONPATH=".:tests" "$python" -B -u tests/check_overlap_reference.py --root "$root" --device cuda
fi
exec "$python" -B -u -m training.reuse.train --root "$root" --gpu "$gpu" --out "$out" \
    --features "$features" --limit "$limit" "${args[@]}"
