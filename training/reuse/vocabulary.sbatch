#!/bin/bash
#SBATCH --job-name=hpml-vocab
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --constraint=mem512
#SBATCH --time=03:10:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
out="$root/research-reuse-dec12/offline/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_vocabulary.py'
module=training.reuse.vocabulary
if [[ ${1:-} == --physical ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_forecast_checks test_forecast_graph test_packed_head
    module=training.reuse.forecast_cpu
elif [[ ${1:-} == --forecast ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_forecast_vocab test_forecast_replay test_narrow
    module=training.reuse.forecast_replay
fi
exec "$python" -B -u -m "$module" --root "$root" --out "$out" "$@"
