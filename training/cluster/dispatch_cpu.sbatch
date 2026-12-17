#!/usr/bin/env bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
root=$1
export SLURM_CONF=/etc/slurm/slurm.conf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$root/../envs/team-peagle-cu124-py310/bin/python" "$root/control/dispatch_queue.py" watch --root "$root" --plan "$2" --plan-sha256 "$3" --controller-index "$4"
