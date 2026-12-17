#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-quality-cpu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=05:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
original=${1:?Supply the original 24-question run}
panel=${2:?Supply the frozen development panel}
out=${3:?Select a private destination}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
echo "CPU $REUSE_COMMIT on $(hostname) at $(date -Iseconds)"
"$python" -B -m unittest test_quality_panel test_cpu_quality
exec "$python" -B -m training.reuse.cpu_quality --root "$root" --reference "$original" \
    --study "$panel" --out "$out/$REUSE_COMMIT/$SLURM_JOB_ID"
