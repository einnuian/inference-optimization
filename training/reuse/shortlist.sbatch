#!/bin/bash
#SBATCH --job-name=hpml-shortlist
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --constraint=mem512
#SBATCH --time=11:55:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export REUSE_COMMIT=${REUSE_COMMIT:-$(basename "$PWD")}
trial=shortlist
extra=()
if [[ ${1:-} == --scores ]]; then
    test "$#" = 3
    trial=score
    extra=(--contexts "$3")
    shift
elif (( $# != 1 )); then
    exit 2
fi
features=${1:?Pass the validation folder}
out="$root/research-reuse-dec12/pilot/$REUSE_COMMIT/$trial"
sha256sum --check --quiet release.sha256
echo "CPU development only. Source $REUSE_COMMIT on $(hostname)"
lscpu | grep -E '^(Model name|CPU.s.|NUMA node.s.)' | head -5
PYTHONPATH=.:tests "$python" -B -m unittest test_shortlist_loss test_shortlist_train test_compact
if [[ $trial == score ]]; then
    test -s "$2/contexts.json"
    PYTHONPATH=.:tests "$python" -B -m unittest test_score_context test_score_memory test_score_train
fi
exec "$python" -B -u -m "training.reuse.${trial}_train" --root "$root" --features "$features" --out "$out" "${extra[@]}"
