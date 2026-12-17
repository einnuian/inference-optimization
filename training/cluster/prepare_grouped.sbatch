#!/usr/bin/env bash
#SBATCH --job-name=hpml-grouped-corpus
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
umask 077
HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
HPML_DATA_SRC=${HPML_DATA_SRC:-"$HPML_TRAIN_ROOT/control/training"}
HPML_COVERAGE=${1:?Pass provisional or final as the first job argument.}
case "$HPML_COVERAGE" in
    provisional) HPML_SPEED_ARGS=() ;;
    final) HPML_SPEED_ARGS=(--speed-dir "$HPML_TRAIN_ROOT/data/speed-v11-native") ;;
    *) echo "Expected provisional or final" >&2; exit 2 ;;
esac
export HF_HOME=${HF_HOME:-"$HPML_ROOT/cache/huggingface"}
export UV_CACHE_DIR="$HPML_ROOT/cache/uv" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
HPML_DATA_PYTHON="$HPML_ROOT/envs/team-peagle-cu124-py310/bin/python"
HPML_DATA_TARGET="$HPML_TRAIN_ROOT/envs/grouped-data-py310"
mkdir -p "$HPML_TRAIN_ROOT/envs"
(
    flock -x 9
    if [[ ! -f "$HPML_DATA_TARGET/.ready" ]]; then
        HPML_TARGET_TEMP=$(mktemp -d "$HPML_TRAIN_ROOT/envs/grouped-data.XXXXXXXX")
        "$HPML_ROOT/envs/uv-bootstrap/bin/uv" pip install --python "$HPML_DATA_PYTHON" \
            --target "$HPML_TARGET_TEMP" --only-binary :all: --no-deps 'ijson==3.3.0' 'pyahocorasick==2.2.0'
        PYTHONPATH="$HPML_TARGET_TEMP" "$HPML_DATA_PYTHON" -c 'import ijson, ahocorasick, pyarrow'
        touch "$HPML_TARGET_TEMP/.ready"
        mv -T "$HPML_TARGET_TEMP" "$HPML_DATA_TARGET"
    fi
) 9>"$HPML_TRAIN_ROOT/envs/grouped-data.lock"
export PYTHONPATH="$HPML_DATA_TARGET${PYTHONPATH:+:$PYTHONPATH}"
HPML_SQLITE_BASE=${SLURM_TMPDIR:-"${TMPDIR:-$HPML_TRAIN_ROOT/data/scratch}"}
mkdir -p "$HPML_SQLITE_BASE"
exec "$HPML_DATA_PYTHON" "$HPML_DATA_SRC/prepare_corpus.py" --coverage "$HPML_COVERAGE" \
    --cache "$HPML_TRAIN_ROOT/data/raw" --benchmarks "$HPML_TRAIN_ROOT/benchmarks" \
    --scratch "$HPML_SQLITE_BASE" --output "$HPML_TRAIN_ROOT/data/grouped-$HPML_COVERAGE" "${HPML_SPEED_ARGS[@]}"
