#!/bin/bash -l
#SBATCH --account=edu
#SBATCH --job-name=hpml-sgl-ada
#SBATCH --partition=short
#SBATCH --qos=free
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --constraint=mem512
#SBATCH --time=05:00:00
set -euo pipefail
umask 077
variant=${1:---development}
case "$variant" in --development|--hopper) ;; *) exit 2 ;; esac
dest_root=${2:-}
if [[ $variant == --hopper ]]; then
    test -d "$dest_root"
    sha256sum --check --quiet release.sha256
fi
module load apptainer/1.4.5
cd "${HPML_TRAIN_ROOT:-/insomnia001/depts/edu/users/$USER/hpml-baselines/training-20261203}/research-reuse-dec12"
base=$(realpath ../..)
image="$base/containers/sglang-0.5.19-cu129-amd64.sif"
echo "fe0ee69a21e3b03a7d5e7f8413d86a41b744da36b344425fb8c033d2739e3e63  $image" | sha256sum -c -
export APPTAINER_TMPDIR="$TMPDIR" APPTAINER_CACHEDIR="$TMPDIR/ctr_cache"
build="$PWD/native-qwen3-8b/build"
test "$(git -C "$build/sglang-src" rev-parse HEAD)" = 94602c9c2b7cbdb8efd5c52802dac6a1c180089e
git -C "$build/sglang-src" diff --quiet HEAD -- python/sglang/kernels/aot
work=$(mktemp -d "$TMPDIR/aot.XXXXXXXX")
cp -R "$build/sglang-src/python/sglang/kernels/aot" "$work/aot"

# The upstream loader uses sm90 on H100 and sm100 on CPU, SM86 and SM89.
# Retain the original math flags and install paths for each target.
python3 - "$work/aot" "$variant" <<'FLAGS'
from pathlib import Path
import sys
base = Path(sys.argv[1])
def replace(path, before, after):
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(before)
    path.write_text(source.replace(before, after))
main = base / "CMakeLists.txt"
replace(main, 'install(TARGETS infllm_ops LIBRARY DESTINATION "sgl_kernel")', "")
replace(base / "cmake/flashmla.cmake", 'install(TARGETS flashmla_ops LIBRARY DESTINATION "sgl_kernel")', "")
skip = "infllm_ops flashmla_ops"
if sys.argv[2] == "--hopper":
    prefix = "Python_add_library(common_ops_sm90_build"
    exclude = "(8|1)"
    if ('"-gencode=arch=compute_90,code=sm_90"' not in main.read_text()
            or "DESTINATION sgl_kernel/sm90)" not in main.read_text()):
        raise ValueError("Missing upstream SM90 target")
else:
    prefix = "Python_add_library(common_ops_sm100_build"
    exclude = "(9|1)"
    skip += " common_ops_sm90_build"
    replace(main, "install(TARGETS common_ops_sm90_build LIBRARY DESTINATION sgl_kernel/sm90)", "")
replace(main, prefix, f'list(FILTER SGL_KERNEL_CUDA_FLAGS EXCLUDE REGEX "^-gencode=arch=compute_{exclude}")\n' + prefix)
with main.open('a') as dst:
    dst.write(f'\nset_target_properties({skip} PROPERTIES EXCLUDE_FROM_ALL TRUE)\n')
FLAGS
printf '%s\n' "$variant" > "$work/variant"
mkdir "$work/deps" "$work/out" "$work/tools"
cp -R "$build/build-tools"/{scikit_build_core*,pathspec*,packaging*,wheel*} "$work/tools/"
# Check both CMake dependency lists before unpacking into the job directory.
python3 - "$work/aot" "$build/deps" <<'PINS'
import hashlib
from pathlib import Path
import re
import sys

src, deps = map(Path, sys.argv[1:])
source = "\n".join((src / name).read_text() for name in ("CMakeLists.txt", "cmake/flashmla.cmake"))
pins = dict(re.findall(r"FetchContent_Declare\(\s+repo-([\w-]+)\s+URL\s+\S+\s+URL_HASH SHA256=(\w{64})", source))
if len(pins) != 7 or {x + ".tar.gz" for x in pins} != {x.name for x in deps.glob("*.tar.gz")}:
    raise RuntimeError("Expected the seven pinned CMake dependencies")
for name, expected in pins.items():
    sha = hashlib.sha256()
    with (deps / (name + ".tar.gz")).open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            sha.update(buf)
    if sha.hexdigest() != expected:
        raise ValueError(f"Source checksum failed for {name}")
    print(expected, name, flush=True)
PINS
for f in "$build"/deps/*.tar.gz;do
  item=$(basename "$f" .tar.gz)
  mkdir "$work/deps/$item"
  tar -xzf "$f" -C "$work/deps/$item" --strip-components=1
done
test -f "$work/deps/flashmla/csrc/python_api.cpp"
cp -a "$work/deps/flashmla-cutlass/." "$work/deps/flashmla/csrc/cutlass/"
df -h "$TMPDIR"
mkdir -p "$work/tmp" "$work/house"
apptainer exec --cleanenv --contain --bind "$work/tmp:/tmp" --env TEMP=/work/tmp --env TMP=/work/tmp --env TMPDIR=/work/tmp --env HOME=/work/house --pwd /work/aot --bind "$work:/work" --env PYTHONPATH=/work/tools --env PIP_NO_INDEX=1 "$image" bash -s <<'BUILD'
set -euo pipefail
df -h /work /tmp
export CMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
export CMAKE_BUILD_PARALLEL_LEVEL=7 MAX_JOBS=7
export CMAKE_ARGS="-DSGL_KERNEL_COMPILE_THREADS=1 -DSGL_KERNEL_ENABLE_FA3=OFF -DENABLE_BELOW_SM90=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON"
for path in /work/deps/*;do
  name=$(basename "$path")
  CMAKE_ARGS="$CMAKE_ARGS -DFETCHCONTENT_SOURCE_DIR_REPO-${name^^}=$path"
done
echo "$CMAKE_ARGS"
python3 -B -m pip wheel -v --no-deps --no-build-isolation --wheel-dir /work/out .
python3 -B -m pip install --target /work/test --no-deps /work/out/*.whl
PYTHONPATH=/work/test python3 -B -c 'import importlib.metadata as m;assert m.version("sglang-kernel")=="0.4.7"'
if [[ $(cat /work/variant) == --hopper ]]; then
    files=(/work/test/sgl_kernel/sm90/common_ops*.so)
    test "${#files[@]}" = 1 && test -s "${files[0]}"
    cuobjdump --list-elf "${files[0]}" > /work/elf.txt
    grep -m1 -E 'sm_90(\.|a\.)' /work/elf.txt
fi
BUILD
dest="${dest_root:-$build}/wheel-$SLURM_JOB_ID";mkdir "$dest"
cp "$work"/out/*.whl "$dest/"
cd "$dest"
sha256sum *.whl | tee sha256
echo 'KERNEL WHEEL READY'
