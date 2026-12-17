#!/usr/bin/env bash
#SBATCH --job-name=hpml-speed-v11
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
HPML_DATA_SRC=${HPML_DATA_SRC:-"$HPML_TRAIN_ROOT/control/training"}
export HF_HOME=${HF_HOME:-"$HPML_ROOT/cache/huggingface"}
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-"$HPML_ROOT/cache/tiktoken"}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset HF_HUB_DISABLE_IMPLICIT_TOKEN
exec "$HPML_ROOT/envs/hspec-cu129-py313/bin/python" "$HPML_DATA_SRC/hydrate_speed.py" \
    --vendor-cache "$HPML_TRAIN_ROOT/sources/nvidia-speed" \
    --state "$HPML_TRAIN_ROOT/data/speed-state/speed-v11.sqlite" \
    --output "$HPML_TRAIN_ROOT/data/speed-v11-native"
