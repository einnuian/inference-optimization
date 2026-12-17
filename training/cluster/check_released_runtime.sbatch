#!/usr/bin/env bash
#SBATCH --job-name=hpml-release-runtime
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
export HPML_ROOT=${HPML_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines}
export HPML_TRAIN_ROOT=${HPML_TRAIN_ROOT:-"$HPML_ROOT/training-20261203"}
export HF_HOME="$HPML_ROOT/cache/huggingface"
export HF_MODULES_CACHE="$HPML_TRAIN_ROOT/cache/released-transformers-modules"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export UV_CACHE_DIR="$HPML_ROOT/cache/uv" UV_LINK_MODE=copy
export PYTHONPATH="$HPML_TRAIN_ROOT/control"
unset PYTHONHOME UV_INDEX UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX UV_FIND_LINKS
uv="$HPML_ROOT/envs/uv-bootstrap/bin/uv"
team="$HPML_ROOT/envs/team-peagle-cu124-py310"
hspec="$HPML_ROOT/envs/hspec-cu129-py313"
isolated="$HPML_TRAIN_ROOT/envs/author-dflash-cu124-py310"
mkdir -p "$HF_MODULES_CACHE" "$HPML_TRAIN_ROOT/envs" "$HPML_TRAIN_ROOT/released-runtime-checks"
exec 9>"$HPML_TRAIN_ROOT/envs/author-dflash-setup.lock"
flock -x 9
# Qualify the preinstalled P-EAGLE converter while keeping all package writes in the new DFlash venv.
"$hspec/bin/python" -m training.check_released_runtime --root "$HPML_TRAIN_ROOT" --method peagle
if [[ ! -x "$isolated/bin/python" ]]; then
    "$uv" --no-config venv --python "$team/bin/python" "$isolated"
fi
py="$isolated/bin/python"
"$py" -c 'import pathlib,sys; assert sys.version_info[:2]==(3,10) and pathlib.Path(sys.prefix).resolve()==pathlib.Path(sys.argv[1]).resolve()' "$isolated"
wheel_url='https://files.pythonhosted.org/packages/6a/6b/2f416568b3c4c91c96e5a365d164f8a4a4a88030aa8ab4644181fdadce97/transformers-4.57.3-py3-none-any.whl#sha256=c77d353a4851b1880191603d36acb313411d3577f6e2897814f333841f7003f4'
"$uv" --no-config pip install --python "$py" --index-url https://pypi.org/simple \
    --find-links https://download.pytorch.org/whl/cu124/torch/ "transformers @ $wheel_url" \
    'torch==2.6.0+cu124' 'datasets==3.6.0' 'huggingface_hub==0.36.2'
"$uv" --no-config pip check --python "$py"
"$py" -c 'import torch,transformers,datasets; assert torch.__version__=="2.6.0+cu124" and torch.version.cuda=="12.4" and transformers.__version__=="4.57.3" and datasets.__version__=="3.6.0"'
"$uv" --no-config pip freeze --python "$py" > "$isolated/installed.txt.tmp"
mv "$isolated/installed.txt.tmp" "$isolated/installed.txt"
"$py" -m training.check_released_runtime --root "$HPML_TRAIN_ROOT" --method dflash-author
