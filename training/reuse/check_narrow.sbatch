#!/bin/bash
#SBATCH --job-name=hpml-head-check
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --constraint=mem512
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}

sha256sum --check --quiet release.sha256
"$python" -B -m unittest discover -s tests -p 'test_static_qwen.py'
"$python" -B -m unittest discover -s tests -p 'test_fork.py'
"$python" -B -m unittest discover -s tests -p 'test_graphdraft.py'
PYTHONPATH=.:tests "$python" -B -m unittest test_narrow test_vocabulary test_offpath test_history_readout test_suffix_ids test_extended_tree test_joint test_depth test_mtp_tree test_rivals test_segments
if [[ ${1:-} == --tree-temperature ]]; then
    PYTHONPATH=.:tests "$python" -B -m unittest test_temperature
fi
if [[ ${1:-} == --search ]]; then
    PYTHONPATH=.:tests "$python" -B -m unittest test_search_sweep test_search_study test_profile_tree
    out="$root/research-reuse-dec12/offline/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
    shift
    "$python" -B -u -m training.reuse.search_replay --out "$out" "$@"
    set -- --search
fi
exec "$python" -B -u -m training.reuse.check_narrow --root "$root" "$@"
