#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-update72
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --time-min=00:58:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
plan=${1:?Supply the verified input receipt}
out=${2:?Set the output parent}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True REUSE_COMMIT=${PWD##*/}
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    "NVIDIA H100 NVL") gpu=H100 ;;
    "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
    *) echo "Unrecognized target" >&2; exit 2 ;;
esac
echo "COMPACT $REUSE_COMMIT $SLURM_JOB_ID $gpu on $(hostname) at $(date -Iseconds)"
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_update_frequency test_update_inputs test_matched_round1
dest="$out/$REUSE_COMMIT/$SLURM_JOB_ID"
exec "$python" -B -u -m training.reuse.train --root "$root" --out "$dest" --gpu "$gpu" \
    --match-round1 --matched-accumulation --update-inputs "$plan" --mode prefix --limit 72 --turns-per-update 512
