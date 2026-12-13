#!/bin/bash
#SBATCH --job-name=hpml-mtp-tree
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=52G
#SBATCH --time=00:55:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
out="$root/research-reuse-dec12/offline/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_mtp_*.py'
module=training.reuse.mtp_replay
if [[ ${1:-} == --compare ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_tree_comparison test_retrieval_probe test_gated test_initialization
    module=training.reuse.tree_comparison
elif [[ ${1:-} == --cross-references ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_cross_references test_branch_confirm test_branch_summary
    module=training.reuse.cross_references
elif [[ ${1:-} == --branch-confirm ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_branch_confirm test_branch_panel test_first_choices
    module=training.reuse.branch_confirm
elif [[ ${1:-} == --branch-panel ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_branch_panel test_ranking_probe
    module=training.reuse.branch_panel
elif [[ ${1:-} == --first-choices ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_first_choices test_tree_comparison test_retrieval_probe
    module=training.reuse.width_probe
elif [[ ${1:-} == --literal ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_literal_attention test_literal_probe test_retrieval_probe
    module=training.reuse.literal_probe
elif [[ ${1:-} == --retrieval ]]; then
    shift
    PYTHONPATH=.:tests "$python" -B -m unittest test_retrieval_probe test_continuation
    module=training.reuse.retrieval_probe
elif [[ ${1:-} == --copy ]]; then
    shift
    "$python" -B -m unittest discover -s tests -p 'test_copy_tree.py'
    module=training.reuse.copy_replay
fi
exec "$python" -B -u -m "$module" --root "$root" --out "$out" "$@"
