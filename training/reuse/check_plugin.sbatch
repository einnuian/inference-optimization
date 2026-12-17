#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-sgl-check
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:25:00
# Load the exact runtime and register the plugin before requesting GPU measurements.
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}
base=$(dirname "$root")
study="$root/research-reuse-dec12"
kernel=${1:?Pass the directory containing the verified kernel wheel}
module load apptainer/1.4.5
sha256sum --check --quiet release.sha256
(cd "$kernel" && sha256sum --check sha256)
files=("$kernel"/sglang_kernel-0.4.7-*.whl)
test "${#files[@]}" = 1
sha=$(sha256sum < "${files[0]}" | cut -d' ' -f1)
grep -q "^$sha " "$kernel/sha256"
image="$base/containers/sglang-0.5.19-cu129-amd64.sif"
echo "fe0ee69a21e3b03a7d5e7f8413d86a41b744da36b344425fb8c033d2739e3e63  $image" | sha256sum -c -
work=$(mktemp -d "$TMPDIR/check-sgl.XXXXXXXX")
mkdir "$work/t" "$work/cache" "$work/home"
export APPTAINER_TMPDIR="$work/t" APPTAINER_CACHEDIR="$work/cache"
"$root/envs/baselines-torch291-cu126/bin/python" -B -m zipfile -e "${files[0]}" "$work/kernel"
if [[ ${2:-} == --hopper ]]; then
    libraries=("$work/kernel/sgl_kernel/sm90"/common_ops*.so)
    test "${#libraries[@]}" = 1
    test -s "${libraries[0]}"
fi
installed="$study/native-qwen3-8b/sgl020"
plugin=07f326a047f1d6c2f2a10451d80799499dad1406
test "$(git -C "$study/peers/dspine-v1" rev-parse HEAD)" = "$plugin"
git -C "$study/peers/dspine-v1" diff --quiet HEAD -- sglang_dspine
diff -qr -x __pycache__ "$study/peers/dspine-v1/sglang_dspine" "$installed/sglang_dspine"
apptainer exec --cleanenv --contain --bind "$work:/job" --bind "$installed:/runtime" \
    --bind "$PWD:/source" --bind "$work/t:/tmp" --pwd /source --env HOME=/job/home \
    --env PYTHONPATH=/job/kernel:/runtime:/source --env HPML_DSPINE_SOURCE="$plugin" \
    --env OMP_NUM_THREADS=4 --env HF_HUB_OFFLINE=1 --env PYTHONDONTWRITEBYTECODE=1 \
    "$image" python3 -B - <<'CHECK'
from pathlib import Path
from training.reuse.native_engine import check_plugin

print(check_plugin(), flush=True)
import sglang
from sglang.srt.plugins import load_plugins
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

if not Path(sglang.__file__).is_relative_to("/runtime"):
    raise ValueError("Unexpected serving runtime")
if len(list(Path("/job/kernel/sgl_kernel/sm100").glob("common_ops*.so"))) != 1:
    raise ValueError("Missing CUDA library")
load_plugins()
algorithm = SpeculativeAlgorithm.from_string("DSPINE")
if not algorithm.is_dflash_family() or not algorithm.supports_target_verify_for_draft():
    raise RuntimeError("Native DSpine failed to register")
print("Registered", algorithm, "with", sglang.__file__)
CHECK
echo "Native package checks passed for $sha"
