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
PYTHONPATH=.:tests "$python" -B -m unittest test_narrow test_vocabulary test_extended_tree test_joint test_depth test_mtp_tree test_rivals test_segments
exec "$python" -B -u -m training.reuse.check_narrow --root "$root"
