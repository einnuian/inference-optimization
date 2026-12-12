#!/bin/bash
#SBATCH --job-name=hpml-verify
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
out="$root/research-reuse-dec12/offline/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_*.py'
"$root/../envs/hspec-cu129-py313/bin/python" -B -m unittest discover -s tests -p 'test_serving.py'
"$python" -B -u -m training.reuse.search_study --gpu cpu --out "$out" "$@"
