#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --time-min=00:10:00
#SBATCH --signal=B:USR1@120
set -euo pipefail
umask 077
export SLURM_CONF=/etc/slurm/slurm.conf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$1"
exec "$2/../envs/tracking-py310/bin/python" -m training.cluster.wandb_sync_controller watch \
    --root "$2" --ordinal "$3"
