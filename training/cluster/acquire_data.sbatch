#!/usr/bin/env bash
#SBATCH --job-name=hpml-pinned-data
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
export HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_ROOT/cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1
"$HPML_ROOT/envs/team-peagle-cu124-py310/bin/python" \
    "$HPML_TRAIN_ROOT/control/training/corpus_sources.py" \
    --cache "$HPML_TRAIN_ROOT/data/raw" --download --hf-cache \
    --benchmarks "$HPML_TRAIN_ROOT/benchmarks"
date -u +%FT%TZ
