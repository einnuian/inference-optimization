#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-horizon-fit
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
mode=${1:?Choose pilot or pair}
parent=${2:?Supply the verified parent name}
match=${3:?Select the Compact exposure study}
features=${4:?Select the original validation features}
out=${5:?Set the private experiment directory}
extra=()
if (( $# == 6 )); then extra=(--dense "$6"); fi
case "$mode" in
    pilot) gpu=cpu; test "${SLURM_GPUS_ON_NODE:-0}" = 0 ;;
    pair)
        case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
            "NVIDIA RTX A6000") gpu=A6000 ;;
            "NVIDIA L40") gpu=L40 ;;
            "NVIDIA L40S") gpu=L40S ;;
            "NVIDIA H100 NVL") gpu=H100 ;;
            "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
            *) echo "Unrecognized device" >&2; exit 2 ;;
        esac ;;
    *) exit 2 ;;
esac
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
echo "PAIR $REUSE_COMMIT $mode $gpu $parent on $(hostname) at $(date -Iseconds)"
OMP_NUM_THREADS=1 "$python" -B -m unittest test_horizon_fit test_horizon_steps test_horizon_loss test_horizons
exec "$python" -B -m training.reuse.horizon_fit --root "$root" --gpu "$gpu" --parent "$parent" \
    --features "$features" --match "$match" --out "$out/$REUSE_COMMIT/$parent/$gpu" "${extra[@]}"
