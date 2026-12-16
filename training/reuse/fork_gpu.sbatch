#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-fork
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=38G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --time=00:55:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
original=${1:?Supply the original 24-question run}
panel=${2:?Supply the development panel}
out=${3:?Select a private destination}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
echo "FORK $REUSE_COMMIT on $(hostname) at $(date -Iseconds)"
args=()
case "${4:-gpu}" in
    cpu) args=(--cpu); [[ -z ${SLURM_JOB_GPUS:-} ]] ;;
    gpu) test -n "${CUDA_VISIBLE_DEVICES:-}" ;;
    *) exit 2 ;;
esac
"$python" -B -m unittest test_quality_panel test_cpu_quality test_fork_gpu test_schedule_state
exec "$python" -B -m training.reuse.fork_gpu "${args[@]}" --root "$root" --reference "$original" \
    --study "$panel" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
