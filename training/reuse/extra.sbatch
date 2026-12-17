#!/usr/bin/env bash
#SBATCH --job-name=hpml-extra
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@240
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
python="$root/envs/baselines-torch291-cu126/bin/python"
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_extra.py'
exec "$python" -B -u -m training.reuse.extra --root "$root" "$@"
