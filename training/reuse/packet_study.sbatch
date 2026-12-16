#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-group-dev
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --time=01:15:00
set -euo pipefail
umask 077
study=${1:?Provide the development panel directory}
match=${2:?Provide the matched Compact run}
parent=${3:?Provide the private results directory}
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
python="$root/envs/baselines-torch291-cu126/bin/python"
test "$#" = 3
test -s "$study/panel.json"
test -s "$match/fixed-4608.pt"
export REUSE_COMMIT=${PWD##*/}
[[ $REUSE_COMMIT =~ ^[a-f0-9]{40}$ ]]
test -n "${CUDA_VISIBLE_DEVICES:-}"
[[ $TMPDIR == /local/slurm-job-* && -O $TMPDIR && ! -L $TMPDIR ]]
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)" in
    "NVIDIA RTX A6000") gpu=A6000 ;;
    "NVIDIA L40") gpu=L40 ;;
    "NVIDIA L40S") gpu=L40S ;;
    "NVIDIA H100 NVL") gpu=H100 ;;
    "NVIDIA H100 PCIe") gpu=H100-PCIe ;;
    *) echo "Unregistered GPU" >&2; exit 2 ;;
esac
work=$(mktemp -d "$TMPDIR/hpml-groups.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export PYTHONPATH=".:tests" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
sha256sum --check --quiet release.sha256
"$python" -B -m unittest test_packet_checks test_packet_decode test_packet_records test_full_groups \
    test_four_caches test_paired_qwen test_paired_decode test_verified_panel test_long_spine test_ordered
out="$parent/$REUSE_COMMIT/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
echo "BEGIN $gpu $REUSE_COMMIT $(date -Iseconds)"
"$python" -B -u -m training.reuse.packet_study --gpu "$gpu" --root "$root" --study "$study" \
    --match "$match" --out "$out"
