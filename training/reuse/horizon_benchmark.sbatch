#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-horizon-eval
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
action=${1:?Supply pilot, preflight or measure}
parent=${2:?Supply the registered parent}
match=${3:?Supply the matched training folder}
study=${4:?Supply the existing math study}
pair=${5:?Supply the paired training outputs}
out=${6:?Supply the private destination}
extra=()
if [[ $# == 7 ]]; then extra+=(--dense "$7"); elif [[ $# != 6 ]]; then exit 2; fi
python="$root/envs/baselines-torch291-cu126/bin/python"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HOME="$root/../cache/huggingface"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export REUSE_COMMIT=${PWD##*/}
case "$action" in
    pilot|preflight) test "${SLURM_GPUS_ON_NODE:-0}" = 0 ;;
    measure)
        case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
            "NVIDIA RTX A6000") gpu=A6000 ;;
            "NVIDIA L40") gpu=L40 ;;
            "NVIDIA L40S") gpu=L40S ;;
            "NVIDIA H100 NVL") gpu=H100 ;;
            "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
            *) echo "Unrecognized target" >&2; exit 2 ;;
        esac
        extra+=(--gpu "$gpu")
        export TRITON_CACHE_DIR
        TRITON_CACHE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hpml-horizon.XXXXXX")
        trap 'rm -rf -- "$TRITON_CACHE_DIR"' EXIT ;;
    *) exit 2 ;;
esac
echo "$action $parent $REUSE_COMMIT on $(hostname) at $(date -Iseconds)"
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_horizon_benchmark test_horizon_runtime test_horizon_graph \
    test_horizon_load test_native_score test_task_cost
"$python" -B -u -m training.reuse.horizon_benchmark "$action" --parent "$parent" --root "$root" \
    --pair "$pair" --match "$match" --study "$study" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}" \
    "${extra[@]}"
