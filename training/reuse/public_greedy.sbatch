#!/usr/bin/env bash
#SBATCH --job-name=hpml-public-audit
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
export HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_ROOT/cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$HPML_ROOT/envs/hspec-cu129-py313/bin/python"
export PYTHONPATH="$HPML_TRAIN_ROOT/envs/generated-screen-py313${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_XET_NUM_CONCURRENT_RANGE_GETS=4
sha256sum --check --quiet release.sha256
"$py" -B -c 'import ijson, ahocorasick, pyarrow, transformers, huggingface_hub'
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
out="$HPML_TRAIN_ROOT/research-reuse-dec12/public/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
"$py" -B -m unittest discover -s tests -p test_public_greedy.py
exec "$py" -B -m training.reuse.public_greedy --root "$HPML_TRAIN_ROOT" --out "$out"
