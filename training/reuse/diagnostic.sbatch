#!/bin/bash
#SBATCH --job-name=hpml-draft-pairs
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=05:30:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
out="$root/research-reuse-dec12/offline/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_diagnostic.py'
if [[ ${1:-} == --with-trees ]]; then
    # Keep the host and thread count fixed between the chain and tree replays.
    panel=${2:?Pass the tree comparison name}
    features=${3:?Pass the original feature directory}
    shift 3
    [[ ${1:-} == --compact && $# -ge 2 ]] || exit 2
    PYTHONPATH=.:tests "$python" -B -m unittest test_tree_comparison test_initialization
    if [[ $panel == shortlist ]]; then
        PYTHONPATH=.:tests "$python" -B -m unittest test_shortlist_replay
    fi
    "$python" -B -u -m training.reuse.diagnostic --root "$root" --out "$out" \
        --trace-ranks --replay "$features" "$@"
    exec "$python" -B -u -m training.reuse.tree_comparison --root "$root" --out "$out/tree" \
        --panel "$panel" --features "$features" --replay "$out" "$@"
fi
exec "$python" -B -u -m training.reuse.diagnostic --root "$root" --out "$out" "$@"
