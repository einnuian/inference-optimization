#!/bin/bash
# Prepare a private, versioned overlay for the first public Qwen3-8B plugin.
set -euo pipefail
umask 077
root=${HPML_TRAIN_ROOT:?Set HPML_TRAIN_ROOT to the existing training root}
base=$(dirname "$root")
study="$root/research-reuse-dec12"
py="$root/envs/baselines-torch291-cu126/bin/python"
uv="$base/envs/uv-bootstrap/bin/uv"
export UV_CACHE_DIR="$base/cache/uv" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$study/peers" "$study/native-qwen3-8b/build/deps"
cd "$study/native-qwen3-8b"
plugin=07f326a047f1d6c2f2a10451d80799499dad1406
sglang=94602c9c2b7cbdb8efd5c52802dac6a1c180089e
if ! test -d ../peers/dspine-v1; then
    git clone --no-checkout https://github.com/Tencent/DSpine.git ../peers/dspine-v1
    git -C ../peers/dspine-v1 checkout --detach "$plugin"
fi
if ! test -d build/sglang-src; then
    git clone --branch v0.5.20 --depth=1 --filter=blob:none --sparse \
        https://github.com/sgl-project/sglang.git build/sglang-src
    git -C build/sglang-src sparse-checkout set python/sglang/kernels/aot
fi
test "$(git -C ../peers/dspine-v1 rev-parse HEAD)" = "$plugin"
test "$(git -C build/sglang-src rev-parse HEAD)" = "$sglang"
git -C ../peers/dspine-v1 diff --quiet HEAD
git -C build/sglang-src diff --quiet HEAD
wheel=sglang-0.5.20-cp312-cp312-manylinux_2_34_x86_64.whl
sha=ffaced7e91c3536c63077b16b08210b5c1a2f362418e9841a8767d5e019cf08a
if ! test -f "$wheel"; then
    url=https://files.pythonhosted.org/packages/34/33/a253bf07c3973f2ad0f9fec4f30f8aadf9242705dfa3e9f36f0fe9dd0b60
    curl --retry 2 -fsSL "$url/$wheel" -o "$wheel.part"
    echo "$sha  $wheel.part" | sha256sum -c -
    mv "$wheel.part" "$wheel"
fi
echo "$sha  $wheel" | sha256sum -c -
if ! test -d sgl020; then
    "$uv" pip install --python "$py" --target "$PWD/sgl020" --no-deps "$wheel" ../peers/dspine-v1
fi
diff -qr -x __pycache__ ../peers/dspine-v1/sglang_dspine sgl020/sglang_dspine
test -f sgl020/sglang-0.5.20.dist-info/METADATA
test -f sgl020/sglang_dspine-0.1.0.dist-info/METADATA
cd build
if ! test -d build-tools; then
    "$uv" pip install --python "$py" --target build-tools --no-deps \
        scikit-build-core==0.11.6 wheel==0.48.0 pathspec==1.1.1 packaging==26.4
fi
"$py" -B - <<'SOURCES'
import hashlib
from pathlib import Path
import re
import subprocess

aot = Path("sglang-src/python/sglang/kernels/aot")
source = "\n".join((aot / name).read_text() for name in ("CMakeLists.txt", "cmake/flashmla.cmake"))
pins = re.findall(r"FetchContent_Declare\(\s+repo-([\w-]+)\s+URL\s+https://\$\{GITHUB_ARTIFACTORY\}/"
                  r"([\w-]+/[\w-]+)/archive/([.\w-]+)\.tar\.gz\s+URL_HASH SHA256=(\w{64})", source)
expected = {"flashmla", "flashmla-cutlass", "cutlass", "triton", "fmt", "flash-attention", "flashinfer"}
if {parts[0] for parts in pins} != expected or len(pins) != len(expected):
    raise RuntimeError("The pinned CMake sources changed")
for name, project, rev, sha in pins:
    dest = Path("deps", name + ".tar.gz")
    path = dest if dest.is_file() else dest.with_suffix(".part")
    if path != dest:
        url = f"https://codeload.github.com/{project}/tar.gz/{rev}"
        subprocess.run(["curl", "--retry", "2", "-fsSL", url, "-o", path], check=True)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Source checksum failed for {name}")
    if path != dest:
        path.rename(dest)
    print(sha, dest, flush=True)
SOURCES
