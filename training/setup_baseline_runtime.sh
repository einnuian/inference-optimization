#!/usr/bin/env bash
# Usage: bash setup_baseline_runtime.sh RUN_ROOT PYTHON_3_11_OR_3_12
set -euo pipefail
umask 077
root=${1:?Pass the absolute training root}
python=${2:?Pass an absolute path to Python 3.11 or 3.12}
[[ "$root" = /* && "$python" = /* ]]
"$python" -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12), sys.version'
mkdir -p "$root/sources" "$root/envs"
exec 9>"$root/envs/setup-baselines.lock"
flock 9
deep_pin=005e03b81cec38b7da6399833d609ee89a2587f2
spec_pin=3251ed020cfc954717c1d075d83dca8721713f0c
checkout() {
    local url="$1" pin="$2" target="$3"
    if [[ ! -e "$target" ]]; then
        local scratch
        scratch=$(mktemp -d "$root/sources/.checkout.XXXXXXXX")
        git -C "$scratch" init --quiet
        git -C "$scratch" fetch --quiet --depth=1 "$url" "$pin"
        git -C "$scratch" checkout --quiet --detach FETCH_HEAD
        mv "$scratch" "$target"
    fi
    test "$(git -C "$target" rev-parse HEAD)" = "$pin"
    git -C "$target" diff --exit-code HEAD --quiet
}
checkout https://github.com/deepseek-ai/DeepSpec.git "$deep_pin" "$root/sources/deepspec"
checkout https://github.com/vllm-project/speculators.git "$spec_pin" "$root/sources/speculators"
env_dir="$root/envs/baselines-torch291-cu126"
if [[ ! -x "$env_dir/bin/python" ]]; then "$python" -m venv "$env_dir"; fi
py="$env_dir/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu126 \
    'torch==2.9.1' 'torchvision==0.24.1' 'torchaudio==2.9.1'
"$py" -m pip install -r "$root/sources/deepspec/requirements.txt" "$root/sources/speculators"
"$py" -m pip check
PYTHONPATH="$root/sources/deepspec" "$py" - <<'PY'
from importlib.metadata import version
import torch
from deepspec.trainer import Qwen3DSparkTrainer, Qwen3Eagle3Trainer
from speculators.models.peagle.core import PEagleDraftModel
assert torch.__version__.split("+")[0] == "2.9.1" and torch.version.cuda == "12.6"
for name, expected in {"triton":"3.5.1","transformers":"5.10.2","datasets":"4.8.5"}.items():
    assert version(name) == expected, (name, version(name))
print("Baseline trainer import check passed", torch.__version__, torch.version.cuda)
PY
"$py" -m pip freeze > "$env_dir/installed.txt"
