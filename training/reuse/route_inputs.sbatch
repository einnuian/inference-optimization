#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-routes
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --constraint=mem512|mem1024
#SBATCH --time=02:30:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
cohort=${1:?Select compact or math}
grids=${2:?Supply the proposal directory}
out=${3:?Select a private destination}
case "$cohort" in
    compact) test "$#" = 4; args=(--states "$4") ;;
    math) test "$#" = 5; args=(--reference "$4" --study "$5") ;;
    *) exit 2 ;;
esac
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
program=route_inputs
if [[ ${HPML_QUARTETS:-0} == 1 ]]; then
    program=quartet_report
elif [[ ${HPML_QUARTETS:-0} == 2 ]]; then
    program=hardware_width
fi
sha256sum --check --quiet release.sha256
OMP_NUM_THREADS=1 "$python" -B -m unittest test_route_inputs test_route_study test_leaf_prediction test_leaf_actions
if [[ $program == quartet_report || $program == hardware_width ]]; then
    OMP_NUM_THREADS=1 "$python" -B -m unittest test_quartet_width test_hardware_width
fi
exec "$python" -B -m "training.reuse.$program" "$cohort" --root "$root" --grids "$grids" \
    --out "$out/$REUSE_COMMIT/$cohort-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}" "${args[@]}"
