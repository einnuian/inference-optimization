#!/bin/bash
#SBATCH --job-name=hpml-native-cpu
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --constraint=mem512
#SBATCH --time=00:45:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_native_panel test_graphdraft test_temperature test_static_qwen test_serving \
    test_native_score test_engine_schedule test_task_cost
profile=${2:-joint}
if [[ $profile == fold ]]; then
    "$python" -B -m unittest test_fold_benchmark test_folded test_fold_probe
fi
exec "$python" -B -u -m training.reuse.native_panel cpu-check --profile "$profile" --root "$root" --study "${1:?Supply the frozen GSM8K folder}" --out "$TMPDIR"
