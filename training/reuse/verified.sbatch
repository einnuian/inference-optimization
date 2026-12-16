#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-verified
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
design=${1:?Select a registered study}
panel=${2:?Select the frozen 32-question panel}
export HPML_VERIFIED_ROOT=${3:?Select the private parent of source and runs}
input=${4:?Select the matched run, kernel build or dense cohort}
case "${5:-both}" in
    both) samples=(24 30) ;;
    24|30) samples=("$5") ;;
    *) exit 2 ;;
esac
for count in "${samples[@]}"; do
    echo "BEGIN $design $count $(date -Iseconds)"
    args=(--verification "$design")
    case "$design" in
        pool31) test "$count" = 24 && test "${#samples[@]}" = 1 || exit 2
                export HPML_MATCH="$input"; args+=(depth "$count" "$panel") ;;
        p1) export HPML_MATCH="$input"; args+=(depth "$count" "$panel") ;;
        p2) args+=(--mirrored dspine-depth "$count" "$panel" "$input") ;;
        p3) export HPML_DENSE="$input"; args+=(depth "$count" "$panel") ;;
        updates)
            export HPML_MATCH="$input" HPML_UPDATE_RUN=${6:?Select the 72-update control directory}
            args+=(depth "$count" "$panel") ;;
        *) exit 2 ;;
    esac
    bash training/reuse/native.sbatch "${args[@]}"
done
