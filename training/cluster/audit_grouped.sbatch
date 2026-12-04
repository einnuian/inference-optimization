#!/usr/bin/env bash
#SBATCH --job-name=hpml-corpus-audit
#SBATCH --partition=short
#SBATCH --account=edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/aa5886/hpml-baselines}
HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_ROOT/cache/huggingface" HF_HUB_OFFLINE=1
export PYTHONPATH="$HPML_TRAIN_ROOT/envs/grouped-data-py310:$HPML_TRAIN_ROOT/control/training" PYTHONDONTWRITEBYTECODE=1
exec "$HPML_ROOT/envs/team-peagle-cu124-py310/bin/python" "$HPML_TRAIN_ROOT/control/training/audit_grouped.py" \
    --corpus "$HPML_TRAIN_ROOT/data/grouped-final" --raw "$HPML_TRAIN_ROOT/data/raw" \
    --benchmarks "$HPML_TRAIN_ROOT/benchmarks" --speed "$HPML_TRAIN_ROOT/data/speed-v11-native" \
    --output "$HPML_TRAIN_ROOT/data/grouped-final-audit-${SLURM_JOB_ID}.json"
