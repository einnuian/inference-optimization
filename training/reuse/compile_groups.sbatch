#!/bin/bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --job-name=hpml-compile-four
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
umask 077
if (( $# > 1 )) || [[ $# == 1 && $1 != --switching && $1 != --wide ]]; then
    echo "Usage: sbatch training/reuse/compile_groups.sbatch [--switching|--wide]" >&2
    exit 2
fi
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
export PYTHONPATH=".:tests" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
sha256sum --check --quiet release.sha256
export TRITON_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hpml-compile-groups.XXXXXXXX")"
trap 'rm -rf -- "$TRITON_CACHE_DIR"' EXIT
"$python" -B -m unittest test_full_groups test_four_caches test_paired_qwen test_paired_decode \
    test_paired_benchmark test_ordered test_static_qwen
if [[ ${1:-} == --switching ]]; then
    "$python" -B -m unittest test_width_switch test_switch_shapes test_packet_checks
elif [[ ${1:-} == --wide ]]; then
    "$python" -B -m unittest test_compile_wide test_interleaved_matmul test_wide_graph
fi
"$python" -B -u -m training.reuse.compile_groups "$@"
