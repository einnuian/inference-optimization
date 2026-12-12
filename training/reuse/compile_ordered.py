"""Offline compilation for the two development GPU architectures."""
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton

from .ordered import _partial, _combine


def check(arch, kernel, sig, constants, warps, stages):
    src = ASTSource(kernel, signature={**sig, **{k: "constexpr" for k in constants}}, constexprs=constants)
    binary = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                            options={"num_warps": warps, "num_stages": stages, "enable_fp_fusion": False})
    print(arch, kernel.__name__, constants, "shared", binary.metadata.shared)
    if binary.metadata.shared > 99*1024:
        raise ValueError("Kernel exceeds available shared memory")


def main():
    for arch in [86, 89]:
        sig = dict(q="*bf16", k="*bf16", v="*bf16", position="*i64", route="*i64",
                   output="*fp32", maximum="*fp32", mass="*fp32")
        for n, routed in [(1, False), (8, False), (12, False), (16, False), (16, True)]:
            check(arch, _partial, sig, dict(rows=n, capacity=1536, routed=routed), 4, 2)
        check(arch, _combine, dict(position="*i64", partial="*fp32", maximum="*fp32",
                                    mass="*fp32", out="*bf16"), dict(splits=24, padded=32), 2, 3)


if __name__ == "__main__":
    main()
