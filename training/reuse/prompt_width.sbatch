#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-prompt-width
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=01:30:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
reference=${1:?Select the historical Qwen run}
panel=${2:?Specify the original panel}
previous=${3:?Specify the three-schedule CPU study}
out=${4:?Select a private output directory}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_prompt_width test_schedule_state test_fork_gpu
exec "$python" -B -m training.reuse.prompt_width --root "$root" --reference "$reference" --study "$panel" \
    --previous "$previous" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
