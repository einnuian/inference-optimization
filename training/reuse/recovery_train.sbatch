#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-recovery-fit
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@300
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
[[ $# == 6 || $# == 7 ]]
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
[[ $TMPDIR == /local/slurm-job-* && -O $TMPDIR && ! -L $TMPDIR ]]
work=$(mktemp -d "$TMPDIR/hpml-fit.XXXXXXXX")
export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export CUDA_CACHE_PATH="$work/cuda"
case "$1" in
    cpu) test "${SLURM_GPUS_ON_NODE:-0}" = 0; gpu=cpu ;;
    dev|h100)
        test -n "${CUDA_VISIBLE_DEVICES:-}"
        case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
            "NVIDIA RTX A6000") gpu=A6000 ;;
            "NVIDIA L40") gpu=L40 ;;
            "NVIDIA L40S") gpu=L40S ;;
            "NVIDIA H100 NVL") gpu=H100 ;;
            "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
            *) echo "Unexpected GPU" >&2; exit 2 ;;
        esac
        [[ $1 == h100 && $gpu == H100* || $1 == dev && $gpu != H100* ]]
        nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader ;;
    *) exit 2 ;;
esac
args=()
if [[ $# == 7 ]];then args=(--resume "$7");fi
echo "TRAIN $SLURM_JOB_ID $REUSE_COMMIT $gpu $(hostname) $(date -Iseconds)"
OMP_NUM_THREADS=1 "$python" -B -m unittest test_committed_grid test_recovery_source test_recovery_cache \
    test_recovery_value test_recovery_loss test_recovery_effect test_recovery_diagnostics \
    test_recovery_update test_recovery_train test_recovery_validation
exec "$python" -B -m training.reuse.recovery_train --root "$root" --gpu "$gpu" --states "$2" \
    --match "$3" --schedule "$4" --cache "$5" --scratch "$work" \
    --out "$6/$REUSE_COMMIT/$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}" "${args[@]}"
