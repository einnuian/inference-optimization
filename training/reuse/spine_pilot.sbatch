#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-spine-pilot
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --constraint="A6000|l40|l40s"
#SBATCH --nice=0
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
out=${1:?Supply the private pilot directory}
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    *) echo "Expected an A6000, L40 or L40S" >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" PYTORCH_ALLOC_CONF=expandable_segments:True
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
exec "$root/envs/baselines-torch291-cu126/bin/python" -B -m training.reuse.spine_pilot \
    --root "$root" --gpu "$gpu" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
