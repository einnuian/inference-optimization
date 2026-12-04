#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --time-min=02:00:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
export SLURM_CONF=/etc/slurm/slurm.conf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$1"
exec "$2/../envs/team-peagle-cu124-py310/bin/python" -m training.cluster.completion_controller watch \
    --root "$2" --policy "$3" --sha256 "$4" --ordinal "$5"
