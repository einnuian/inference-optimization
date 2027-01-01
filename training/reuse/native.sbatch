#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-native
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --time=02:50:00
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
base=$(dirname "$root")
study="$root/research-reuse-dec12"
program=native_panel
extra_bind=()
if [[ ${1:-} == --golem-queue || ${1:-} == --golem-queue-cross ]]; then
    program=golem_queue
    design=${1#--}
    shift
elif [[ ${1:-} == --golem || ${1:-} == --golem-only || ${1:-} == --golem-cross || ${1:-} == --golem-cross-only || ${1:-} == --golem-six ]]; then
    program=golem_joint
    design=${1#--}
    shift
elif [[ ${1:-} == --packets ]]; then
    program=packet_joint
    design=packets
    shift
elif [[ ${1:-} == --quality ]]; then
    program=quality_panel
    design=quality
    shift
elif [[ ${1:-} == --verification ]]; then
    program=verified_panel
    design=${2:?Pass a registered verification study}
    shift 2
elif [[ ${1:-} == --isolated ]]; then
    program=score_isolated
    shift
elif [[ ${1:-} == --pairs ]]; then
    program=paired_panel
    shift
elif [[ ${1:-} == --queue ]]; then
    program=stream_panel
    shift
elif [[ ${1:-} == --grouped ]]; then
    program=group_panel
    shift
elif [[ ${1:-} == --slots ]]; then
    program=slot_panel
    shift
fi
mode=()
if [[ ${1:-} == --mirrored ]]; then
    mode=(--mirrored)
    shift
fi
profile=${1:?Pass a controlled or native comparison profile}
count=${2:?Pass 30 for mixed, 24 for the follow-up, or 4, 8, 16 or 32 for scored prefixes}
panel=${3:?Pass the frozen GSM8K directory}
kernel=${4:-}
case "$profile" in
    dspine-depth)
        if [[ $program == golem_joint && ( $design == golem-only || $design == golem-cross-only ) ]]; then
            test -z "$kernel"
        else
            test -f "$kernel/sha256"
        fi ;;
    dspine|dspine-cache|dspine-adaptive|dspine-width|dspine-forecast|joint) test -f "$kernel/sha256" ;;
    dspark|serving) test -z "$kernel" ;;
    compact|fold|scores|retrieval-256|retrieval-2304|retrieval-width-4[234]|cache|depth|adaptive|width|forecast) test -z "$kernel" && test "${#mode[@]}" = 0 ;;
    *) exit 2 ;;
esac
case "$count" in 4|8|16|24|30|32) ;; *) exit 2 ;; esac
if [[ $program == golem_queue ]]; then
    [[ $profile == dspine-depth && ${#mode[@]} == 1 && $count == 24 ]] || exit 2
elif [[ $program == golem_joint ]]; then
    if [[ $design == golem-cross || $design == golem-six ]]; then [[ $count == 24 ]] || exit 2; fi
    if [[ $design == golem-cross-only ]]; then [[ $count == 4 ]] || exit 2; fi
    [[ $profile == dspine-depth && ${#mode[@]} == 1 && ( $count == 4 || $count == 24 ) ]] || exit 2
elif [[ $program == score_isolated ]]; then
    test "$profile:${#mode[@]}:$count" = scores:0:8
elif [[ $program == paired_panel ]]; then
    case "$profile:${#mode[@]}:$count" in
        width:0:8|width:0:24|dspine-width:1:8|dspine-width:1:24) ;;
        *) exit 2 ;;
    esac
elif [[ $program == stream_panel || $program == slot_panel || $program == group_panel ]]; then
    case "$profile:${#mode[@]}:$count" in
        width:0:8|width:0:30|dspine-width:1:8|dspine-width:1:30) ;;
        *) exit 2 ;;
    esac
fi
test "$#" -le 4
test -s "$panel/panel.json"
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    "NVIDIA H100 NVL") gpu=H100 ;;
    "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
    *) echo "Unexpected development GPU" >&2; exit 2 ;;
esac
test -n "${CUDA_VISIBLE_DEVICES:-}"
[[ $TMPDIR == /local/slurm-job-* && -O $TMPDIR && ! -L $TMPDIR ]]
work=$(mktemp -d "$TMPDIR/hpml-native.XXXXXXXX")
dev="$root/envs/baselines-torch291-cu126/bin/python"
vllm="$base/envs/hspec-cu129-py313/bin/python"
export HF_HOME="$base/cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD"
export VLLM_CACHE_ROOT="$work/vllm" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export TRITON_CACHE_DIR="$work/triton" REUSE_COMMIT=$(basename "$PWD")
out="$study/native-runs/$REUSE_COMMIT/$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
if [[ $program == verified_panel || $program == quality_panel || $program == packet_joint || $program == golem_joint || $program == golem_queue ]]; then
    case "$design:$profile:${#mode[@]}" in
        p1:depth:0|p2:dspine-depth:1|p3:depth:0|updates:depth:0) ;;
        rank31:depth:0|pool31:depth:0) test "$count" = 24 ;;
        quality:dspine-depth:0) test "$count" = 24 ;;
        golem:dspine-depth:1|golem-only:dspine-depth:1|golem-cross:dspine-depth:1|golem-cross-only:dspine-depth:1|golem-six:dspine-depth:1) [[ $program == golem_joint && $gpu != H100* ]] || exit 2 ;;
        golem-queue:dspine-depth:1|golem-queue-cross:dspine-depth:1) [[ $program == golem_queue && $gpu != H100* ]] || exit 2 ;;
        packets:joint:1) [[ $count == 4 || $count == 24 ]] ;;
        *) exit 2 ;;
    esac
    private=${HPML_VERIFIED_ROOT:?Select a private directory containing source and runs}
    test "$PWD" -ef "$private/source/$REUSE_COMMIT"
    extra_bind=(--bind "$private:$private")
    out="$private/runs/$REUSE_COMMIT/$design-$count-$gpu-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
fi
echo "Allocation $SLURM_JOB_ID on $(hostname), source $REUSE_COMMIT"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
sha256sum --check --quiet release.sha256
inputs="$root"
if [[ $program == packet_joint || $program == golem_joint || $program == golem_queue ]]; then
    inputs="$work/inputs"
    "$dev" -B -S training/reuse/stage_teacher.py "$root" "$inputs" &
    staged=$!
    extra_bind+=(--bind "$inputs:$inputs")
fi
PYTHONPATH=.:tests "$dev" -B -m unittest test_native_panel test_native_score test_engine_schedule test_serving test_task_cost
if [[ $profile == cache || $profile == dspine-cache ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_cache_cost test_verify_requests
fi
if [[ $profile == depth || $profile == dspine-depth ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_long_spine test_depth_benchmark
fi
if [[ $profile == width || $profile == dspine-width ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_width_benchmark test_long_spine test_ordered
fi
if [[ $profile == forecast || $profile == dspine-forecast ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_forecast_benchmark test_forecast_checks test_forecast_graph test_packed_head
fi
if [[ $profile == adaptive || $profile == dspine-adaptive ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_adaptive_depth test_route_benchmark test_long_spine
fi
if [[ $profile == fold ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_folded test_fold_probe test_fold_benchmark
fi
if [[ $profile == scores ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_score_graph test_score_readout test_score_benchmark
fi
if [[ $profile == retrieval-* ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_retrieval_benchmark test_continuation
fi
if [[ $profile == compact || $profile == retrieval-* ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_history_benchmark test_history_graph test_compact_probe test_copy_tree
    PYTHONPATH=.:tests "$dev" -B -c 'from test_history_graph import parity; print("GPU COPY CHECKS", parity("cuda"))'
fi
args=(--gpu "$gpu" --root "$inputs" --study "$panel" --out "$out")
if [[ $program == golem_joint || $program == golem_queue ]]; then
    wait "$staged"
    PYTHONPATH=.:tests "$dev" -B -m unittest test_stage_teacher test_group_native test_packet_cost \
        test_golem_batch test_golem_records test_golem_study test_golem_joint
    if [[ $design == golem-cross || $design == golem-cross-only || $design == golem-queue-cross || $design == golem-six ]]; then
        args+=(--cross)
        if [[ $design == golem-six ]]; then
            args+=(--wide)
            PYTHONPATH=.:tests "$dev" -B -m unittest test_wide_graph
        fi
        PYTHONPATH=.:tests "$dev" -B -m unittest test_tile_graph test_packet_checks test_interleaved_matmul test_golem_cross
    fi
    if [[ $program == golem_queue ]]; then
        if [[ $design == golem-queue-cross ]]; then
            PYTHONPATH=.:tests "$dev" -B -m unittest test_golem_queue_cross test_wide_graph
        fi
        PYTHONPATH=.:tests "$dev" -B -m unittest test_queue_decode test_queue_results test_golem_queue \
            test_golem_queue_controlled test_golem_queue_native test_golem_queue_metrics
    fi
elif [[ $program == packet_joint ]]; then
    wait "$staged"
    PYTHONPATH=.:tests "$dev" -B -m unittest test_stage_teacher test_packet_checks test_packet_decode test_packet_records \
        test_full_groups test_group_native test_packet_joint test_packet_cost
    args+=(--match "${HPML_MATCH:?Select the matched Compact run}")
fi
if [[ $program == quality_panel ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_quality_panel
    args+=(--reference "${HPML_REFERENCE:?Select the original 24-question run}")
fi
if [[ $program == verified_panel ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_verified_search test_verified_panel
    args+=(--design "$design")
    case "$design" in
        rank31) PYTHONPATH=.:tests "$dev" -B -m unittest test_rank31 ;;
        pool31)
            args+=(--match "${HPML_MATCH:?Select the matched Compact run}")
            PYTHONPATH=.:tests "$dev" -B -m unittest test_pool_tree test_pool_codes test_pool_gpu
            ;;
        p1) args+=(--match "${HPML_MATCH:?Select the directory with the matched training receipt}") ;;
        p3) args+=(--dense "${HPML_DENSE:?Select the directory with the two dense runs}") ;;
        updates)
            PYTHONPATH=.:tests "$dev" -B -m unittest test_update_records test_update_panel
            args+=(--match "${HPML_MATCH:?Supply the two-pass run}" --control "${HPML_UPDATE_RUN:?Supply the 72-update run}") ;;
    esac
fi
if [[ $program == score_isolated ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_score_deploy test_score_deploy_report test_score_isolated test_score_cost
    exec "$dev" -B -u -m training.reuse.score_isolated "${args[@]}"
elif [[ $program == paired_panel ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_paired_benchmark test_paired_native test_paired_score \
        test_paired_qwen test_paired_decode test_paired_probe test_paired_panel test_paired_parity test_paired_latency test_paired_export
elif [[ $program == stream_panel ]]; then
    PYTHONPATH=.:tests "$dev" -B -m unittest test_stream_decode test_stream_probe test_stream_benchmark \
        test_stream_score test_paired_panel test_paired_qwen test_paired_parity test_paired_native
elif [[ $program == slot_panel || $program == group_panel ]]; then
    if [[ $program == group_panel ]]; then
        PYTHONPATH=.:tests "$dev" -B -m unittest test_draft_group test_draft_replay test_group_parity test_group_panel
    fi
    PYTHONPATH=.:tests "$dev" -B -m unittest test_slot_benchmark test_slot_score test_slot_graph \
        test_slot_parity test_slot_decode test_paired_panel test_paired_qwen test_paired_native
fi
cmd=(-B -u -m "training.reuse.$program")
prepare=("${args[@]}" --count "$count" --profile "$profile")
if (( ${#mode[@]} )); then prepare+=(--mirrored); fi
if [[ $program == golem_joint && ( $design == golem-only || $design == golem-cross-only ) ]]; then prepare+=(--controlled-only); fi
if [[ $program == golem_queue || ${design:-} == golem-cross || ${design:-} == golem-cross-only || ${design:-} == golem-six ]]; then
    plan_sha=$("$dev" "${cmd[@]}" prepare "${prepare[@]}")
    [[ $plan_sha =~ ^[a-f0-9]{64}$ ]] || exit 2
    args+=(--plan-sha "$plan_sha")
else
    "$dev" "${cmd[@]}" prepare "${prepare[@]}"
fi

function prepare_sglang() {
    module load apptainer/1.4.5
    local plugin=07f326a047f1d6c2f2a10451d80799499dad1406
    local installed="$study/native-qwen3-8b/sgl020"
    local original="$study/peers/dspine-v1"
    local image="$base/containers/sglang-0.5.19-cu129-amd64.sif"
    test "$(git -C "$original" rev-parse HEAD)" = "$plugin"
    git -C "$original" diff --quiet HEAD -- sglang_dspine
    diff -qr -x __pycache__ "$original/sglang_dspine" "$installed/sglang_dspine"
    echo "fe0ee69a21e3b03a7d5e7f8413d86a41b744da36b344425fb8c033d2739e3e63  $image" | sha256sum -c -
    (cd "$kernel" && sha256sum --check sha256)
    local wheels=("$kernel"/sglang_kernel-0.4.7-*.whl)
    test "${#wheels[@]}" = 1
    local sha
    sha=$(sha256sum < "${wheels[0]}" | cut -d' ' -f1)
    grep -q "^$sha " "$kernel/sha256"
    "$dev" -B -m zipfile -e "${wheels[0]}" "$work/kernel"
    subdir=sm100
    if [[ $gpu == H100* ]]; then subdir=sm90; fi
    libraries=("$work/kernel/sgl_kernel/$subdir"/common_ops*.so)
    test "${#libraries[@]}" = 1
    test -s "${libraries[0]}" || { echo "Missing SGLang $subdir library" >&2; return 2; }
    mkdir -p "$work"/{cache,t,home}
    export APPTAINER_CACHEDIR="$work/cache" APPTAINER_TMPDIR="$work/t"
    apptainer build --sandbox "$work/rootfs" "$image"
    sgl=(apptainer exec --nv --cleanenv --no-home --bind "$base:$base" "${extra_bind[@]}" --bind "$work:/job"
         --bind "$work/t:/tmp" --pwd "$PWD" --env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
         --env "SLURM_JOB_ID=$SLURM_JOB_ID" --env "REUSE_COMMIT=$REUSE_COMMIT"
         --env "HPML_DSPINE_SOURCE=$plugin" --env "HPML_KERNEL_SHA=$sha"
         --env "PYTHONPATH=/job/kernel:$installed:$PWD" --env PYTHONNOUSERSITE=1
         --env HOME=/job/home --env TMPDIR=/job/t --env "HF_HOME=$HF_HOME" --env HF_HUB_OFFLINE=1
         --env OMP_NUM_THREADS=4 --env HF_HUB_DISABLE_TELEMETRY=1 --env TOKENIZERS_PARALLELISM=false
         --env XDG_CACHE_HOME=/job/cache/sgl --env TRITON_CACHE_DIR=/job/cache/triton
         --env TORCHINDUCTOR_CACHE_DIR=/job/cache/inductor --env TORCH_HOME=/job/cache/torch
         --env SGLANG_JIT_CACHE_DIR=/job/cache/jit --env TORCH_EXTENSIONS_DIR=/job/cache/extensions
         --env CUDA_CACHE_PATH=/job/cache/cuda --env FLASHINFER_WORKSPACE_BASE=/job/cache/flashinfer
         --env PYTHONDONTWRITEBYTECODE=1 "$work/rootfs" python3)
}

function run_native_method() {
    local phase=()
    if [[ ${2:--} != - ]]; then phase=(--phase "$2"); fi
    echo "START $1 ${phase[*]} $(date -Iseconds)"
    case "$1" in
        sglang/*) "${sgl[@]}" "${cmd[@]}" engine "${args[@]}" --method "$1" "${phase[@]}" ;;
        vllm/*) PATH="$(dirname "$vllm"):$PATH" "$vllm" "${cmd[@]}" engine "${args[@]}" --method "$1" "${phase[@]}" ;;
        controlled) PYTORCH_ALLOC_CONF=expandable_segments:True "$dev" "${cmd[@]}" controlled "${args[@]}" ;;
        *) return 2 ;;
    esac
}

case "$profile" in
    serving) methods=(vllm/target vllm/dspark vllm/dspark-open-11 vllm/dflash-author) ;;
    compact|fold|scores|retrieval-256|retrieval-2304|retrieval-width-4[234]|cache|depth|adaptive|width|forecast) methods=(controlled) ;;
    dspark) methods=(vllm/target vllm/dspark controlled vllm/dspark-open-11) ;;
    dspine|dspine-cache|dspine-depth|dspine-adaptive|dspine-width|dspine-forecast)
        if [[ $program == golem_joint && ( $design == golem-only || $design == golem-cross-only ) ]]; then
            methods=(controlled)
        elif [[ $program == quality_panel ]]; then
            run_native_method controlled || failed_quality=1
            prepare_sglang
            methods=(sglang/target sglang/dspine)
        else
            prepare_sglang
            methods=(sglang/target controlled sglang/dspine)
        fi ;;
    joint) prepare_sglang; methods=(vllm/target sglang/target vllm/dspark controlled
                                   sglang/dspine vllm/dspark-open-11 vllm/dflash-author) ;;
esac
# The mirrored design starts a fresh process for each native repeat on the same card.
failed=${failed_quality:-0}
if (( ${#mode[@]} )); then
    while IFS=$'\t' read -r method phase; do
        if ! run_native_method "$method" "$phase" </dev/null; then
            echo "FAILED METHOD $method $phase" >&2
            failed=1
        fi
    done < "$out/schedule.tsv"
else
    for ((i=0; i<${#methods[@]}; i++)); do
        index=$i
        if (( SLURM_JOB_ID % 2 )); then index=$((${#methods[@]}-1-i)); fi
        if ! run_native_method "${methods[index]}"; then
            echo "FAILED METHOD ${methods[index]}" >&2
            failed=1
        fi
    done
fi
if ((failed)); then exit 1; fi
"$dev" "${cmd[@]}" score "${args[@]}"
if [[ $program == golem_joint || $program == golem_queue ]]; then
    "$dev" "${cmd[@]}" verify "${args[@]}"
fi
cat "$out/totals.csv"
