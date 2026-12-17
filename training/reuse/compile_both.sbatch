#!/bin/bash
#SBATCH --job-name=hpml-widths
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}

sha256sum --check --quiet release.sha256
export TRITON_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-compile-XXXXX")"
trap 'rm -rf -- "$TRITON_CACHE_DIR"' EXIT
"$python" -B -m training.reuse.compile_ordered

"$python" -B -m training.reuse.compile_kernels
"$python" -B -m unittest discover -s tests -p 'test_*.py'
