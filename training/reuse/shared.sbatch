#!/usr/bin/env bash
#SBATCH --job-name=hpml-prepare
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
: "${HPML_SHARED:?Set HPML_SHARED to a private preparation directory.}"
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
root=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_SHARED/scratch" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_XET_NUM_CONCURRENT_RANGE_GETS=4
export PYTHONPATH="$root/envs/generated-screen-py313${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
py="$HPML_ROOT/envs/hspec-cu129-py313/bin/python"
case "${1:-}" in
  source)
    "$py" -B -m training.reuse.reply_scale --root "$root" --out "$HPML_SHARED/scratch"
    ;;
  lineage)
    "$py" -B -c 'import json, sys
from pathlib import Path
from training.reuse.shared_lineage import verify_local
print(json.dumps(verify_local(Path(sys.argv[1])), sort_keys=True))' "$root"
    ;;
  reference)
    "$py" -B -m training.reuse.shared_reference --root "$root" --base "$HPML_SHARED"
    ;;
  prepare)
    export HF_HOME="$HPML_ROOT/cache/huggingface" HF_HUB_OFFLINE=1
    export ARROW_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    "$py" -B -m unittest discover -s tests -p 'test_shared_*.py'
    "$py" -B -m training.reuse.shared_prepare --root "$root" --base "$HPML_SHARED" --workers "$SLURM_CPUS_PER_TASK"
    ;;
  counts)
    "$py" -B -m training.reuse.shared_accounting --root "$root" --base "$HPML_SHARED"
    ;;
  *) echo "Choose source, lineage, reference, counts or prepare." >&2; exit 2 ;;
esac
