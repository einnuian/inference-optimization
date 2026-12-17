#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-fork-cpu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=03:15:00
set -euo pipefail
test "$#" = 3
exec bash training/reuse/fork_gpu.sbatch "$@" cpu
