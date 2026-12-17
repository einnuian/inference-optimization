#!/bin/bash
#SBATCH --account=edu
#SBATCH --job-name=hpml-rank-probe
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=mem512
#SBATCH --mem=80G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export HF_HOME="$root/../cache/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=".:tests" HF_HUB_DISABLE_PROGRESS_BARS=1
export REUSE_COMMIT=$(basename "$PWD")
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_ranking_probe test_grid test_graphdraft test_mtp_tree test_temperature
output="$root/research-reuse-dec12/offline/$REUSE_COMMIT"
out="$output/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
case "${1:?Choose 0, 1, score, compact, fold, transfer, discount, pair, stream, slots, grouped, score-context, score-replay, prefix-drift, fresh-reference, dual-reference, history-steps, spark-table or routes}" in
    spark-table)
        test "$#" = 4
        "$python" -B -m unittest test_spark_table test_transfer_probe test_discount
        exec "$python" -B -m training.reuse.spark_table --root "$root" --out "$out" --part "$2" --earlier "$3" --later "$4"
        ;;
    dual-reference)
        test "$#" = 5
        "$python" -B -m unittest test_dual_reference test_score_probe test_fresh_reference test_score_context
        exec "$python" -B -m training.reuse.dual_reference --root "$root" --out "$out" --features "$2" --contexts "$3" --models "$4" --references "$5"
        ;;
    fresh-reference)
        test "$#" = 2
        "$python" -B -m unittest test_fresh_reference test_score_context test_literal_probe
        exec "$python" -B -m training.reuse.fresh_reference --root "$root" --out "$out" --features "$2"
        ;;
    prefix-drift)
        test "$#" = 3
        "$python" -B -m unittest test_score_context test_prefix_drift test_fold_probe
        exec "$python" -B -m training.reuse.prefix_drift --root "$root" --out "$out" --features "$2" --contexts "$3"
        ;;
    score-replay)
        test "$#" = 4
        "$python" -B -m unittest test_score_readout test_score_context test_score_replay test_score_probe
        exec "$python" -B -m training.reuse.score_probe --root "$root" --out "$out" --features "$2" --contexts "$3" --models "$4"
        ;;
    score-context)
        test "$#" = 2
        "$python" -B -m unittest test_score_context test_literal_probe
        exec "$python" -B -m training.reuse.score_context --root "$root" --out "$out" --features "$2"
        ;;
    history-steps)
        test "$#" = 3
        "$python" -B -m unittest test_history_steps test_transfer_probe test_discount
        exec "$python" -B -m training.reuse.history_steps --root "$root" --out "$out" --earlier "$2" --later "$3"
        ;;
    grouped)
        test "$#" = 2
        "$python" -B -m unittest test_draft_group test_draft_replay test_group_parity test_slot_decode test_slot_probe
        exec "$python" -B -m training.reuse.slot_probe --root "$root" --out "$out" --math "$2" --grouped
        ;;
    slots)
        test "$#" = 2
        "$python" -B -m unittest test_slot_probe test_slot_parity test_slot_decode test_four_caches
        exec "$python" -B -m training.reuse.slot_probe --root "$root" --out "$out" --math "$2"
        ;;
    stream)
        test "$#" = 2
        "$python" -B -m unittest test_paired_qwen test_paired_decode test_stream_decode test_stream_probe
        exec "$python" -B -m training.reuse.stream_probe --root "$root" --out "$out" --math "$2"
        ;;
    pair)
        test "$#" = 3
        "$python" -B -m unittest test_paired_qwen test_paired_decode test_paired_probe
        exec "$python" -B -m training.reuse.paired_probe --root "$root" --out "$out" --math "$2" --cap "$3"
        ;;
    fold)
        test "$#" = 3
        "$python" -B -m unittest test_folded test_fold_probe
        exec "$python" -B -m training.reuse.fold_probe --root "$root" --out "$out" --features "$2" --original "$3"
        ;;
    routes)
        test "$#" = 3
        "$python" -B -m unittest test_depth_routes test_adaptive_depth test_long_spine test_search_study
        exec "$python" -B -m training.reuse.depth_routes --root "$root" --out "$out" --part "$2" --records "$3"
        ;;
    transfer|discount)
        test "$#" = 3
        "$python" -B -m unittest test_transfer_probe test_long_spine test_copy_tree test_compact_probe
        extra=()
        if [[ $1 == discount ]]; then
            "$python" -B -m unittest test_discount
            extra=(--ranking)
        fi
        exec "$python" -B -m training.reuse.transfer_probe --root "$root" --out "$out" --part "$2" --math "$3" "${extra[@]}"
        ;;
    compact)
        test "$#" = 2
        "$python" -B -m unittest test_compact_probe test_copy_tree test_mtp_replay
        exec "$python" -B -m training.reuse.compact_probe --root "$root" --out "$out" --compact "$2"
        ;;
    0|1) test "$#" = 1; args=(--part "$1") ;;
    score)
        test "$#" = 3
        [[ $2 =~ ^[0-9]+-[0-9]+$ && $3 =~ ^[0-9]+-[0-9]+$ ]]
        args=(--parts "$output/$2" "$output/$3")
        ;;
    *) exit 2 ;;
esac
exec "$python" -B -m training.reuse.ranking_probe --root "$root" --out "$out" "${args[@]}"
