"""Compile the fixed tiling kernels on a CPU node without launching a GPU."""
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

from .matmul import _dot, _sum_parts


def compile_for(arch, kernel, signature, constants, *, warps=4):
    src = ASTSource(kernel, signature={**signature, **{k: "constexpr" for k in constants}},
                    constexprs=constants)
    out = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                         options={"num_warps": warps, "num_stages": 3})
    print(arch, kernel.__name__, constants, "shared", out.metadata.shared)
    if out.metadata.shared > 99*1024:
        raise ValueError("Shared memory exceeds the supported per-block limit")


def main(*, wide=False):
    for arch in (86, 89, 90):
        for n, k in [(4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288), (151936, 4096)]:
            parts = 1 if n >= 8192 else 4
            schedules = ((16, False), (32, False), (64, False), (64, True))
            if wide and n >= 4096:
                schedules += ((128, False),)
            for bm, interleave in schedules:
                compile_for(arch, _dot, dict(x="*bf16", w="*bf16",
                            out="*fp32" if parts > 1 else "*bf16", rows="i32"),
                            dict(n=n, k=k, parts=parts, bn=64, bk=64, bm=bm, interleave=interleave),
                            warps=8 if bm == 128 else 4)
        compile_for(arch, _sum_parts, dict(x="*fp32", out="*bf16", size="i32"), dict(block=256))


if __name__ == "__main__":
    main()
