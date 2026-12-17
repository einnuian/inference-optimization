#!/usr/bin/env bash
#SBATCH --job-name=hpml-two-peers
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
set -euo pipefail
umask 077
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
export HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_ROOT/cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$HPML_TRAIN_ROOT/envs/baselines-torch291-cu126/bin/python"
export HF_XET_NUM_CONCURRENT_RANGE_GETS=4 HF_HUB_DOWNLOAD_TIMEOUT=120
sha256sum --check --quiet release.sha256
exec "$py" -B -m training.reuse.peers --fetch --root "$HPML_TRAIN_ROOT" "$@"
