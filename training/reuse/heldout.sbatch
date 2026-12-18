#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-screen
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
pool=${1:?Supply the verified supplemental pool}
out=${2:?Select an unused private output directory}
test ! -e "$out"
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests"
sha256sum --check --quiet release.sha256
echo "SCREEN $(basename "$PWD") on $(hostname) at $(date -Iseconds)"
"$python" -B -m unittest test_heldout test_math_panel
exec "$python" -B -m training.reuse.heldout --root "$root" --pool "$pool" --out "$out"
