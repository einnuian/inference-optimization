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
case "${HPML_ANALYSIS:-${HPML_QUARTETS:-0}}" in
    0) program=route_inputs ;;
    1) program=quartet_report ;;
    2) program=hardware_width ;;
    3) program=arrival_screen; test "$cohort" = math ;;
    recovery) program=recovery_report ;;
    *) echo "Unknown group study" >&2; exit 2 ;;
esac
sha256sum --check --quiet release.sha256
if [[ $program != route_inputs && $program != recovery_report ]]; then
    for table in math-depth-routes-14392481 mixed-depth-routes-14392482-14392483 verification-rows; do
        test -s "measurements/results/qwen3-draft-reuse/$table.csv" || {
            echo "Include the regression tables under measurements/results/qwen3-draft-reuse" >&2
            exit 2
        }
    done
fi
OMP_NUM_THREADS=1 "$python" -B -m unittest test_route_inputs test_route_study test_leaf_prediction test_leaf_actions
if [[ $program == recovery_report ]]; then
    OMP_NUM_THREADS=1 "$python" -B -m unittest test_recovery_value test_recovery_report
elif [[ $program != route_inputs ]]; then
    OMP_NUM_THREADS=1 "$python" -B -m unittest test_quartet_width test_hardware_width test_arrival_screen test_admission test_admission_order test_concurrency test_stream_decode
fi
exec "$python" -B -m "training.reuse.$program" "$cohort" --root "$root" --grids "$grids" \
    --out "$out/$REUSE_COMMIT/$cohort-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}" "${args[@]}"
