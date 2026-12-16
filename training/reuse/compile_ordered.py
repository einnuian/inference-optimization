"""Compile attention and search for Ampere, Ada and Hopper without a GPU."""
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton

from .ordered import _partial, _combine
from .best_kernel import _search


def check(arch, kernel, sig, constants, warps, stages):
    src = ASTSource(kernel, signature={**sig, **{k: "constexpr" for k in constants}}, constexprs=constants)
    binary = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                            options={"num_warps": warps, "num_stages": stages, "enable_fp_fusion": False})
    print(arch, kernel.__name__, constants, "shared", binary.metadata.shared)
    if binary.metadata.shared > 99*1024:
        raise ValueError("Kernel exceeds available shared memory")


def main():
    for arch in [86, 89, 90]:
        sig = dict(q="*bf16", k="*bf16", v="*bf16", position="*i64", route="*i64",
                   output="*fp32", maximum="*fp32", mass="*fp32")
        for n, routed, shared in [(1, False, False), (8, False, False), (12, False, False),
                                  (16, False, False), (16, True, False), (8, True, True),
                                  (16, True, True), (24, False, False), (32, False, False),
                                  (32, True, False), (32, True, True),
                                  (48, True, False), (48, True, True),
                                  (64, True, False), (64, True, True)]:
            check(arch, _partial, sig, dict(rows=n, capacity=1536, routed=routed, shared=shared), 4, 2)
        for steps, rows in [(7, 7), (7, 15), (15, 15), (15, 31),
                            (23, 47), (23, 63), (31, 47), (31, 63)]:
            check(arch, _search, dict(logp="*fp32", lanes="*i64", depth="*i64",
                                     mask="*i1", parents="*i64"),
                  dict(steps=steps, rows=rows, cap=triton.next_power_of_2(rows*16), four=False), 1, 1)
        for steps in (15, 23, 31):
            check(arch, _search, dict(logp="*fp32", lanes="*i64", depth="*i64",
                                     mask="*i1", parents="*i64"),
                  dict(steps=steps, rows=31, cap=512, four=True), 1, 1)
        for n in (48, 64):
            for route, share in ((False, False), (True, True)):
                check(arch, _partial, sig, dict(rows=n, capacity=2304, routed=route, shared=share), 4, 2)
        for splits in (24, 36):
            check(arch, _combine, dict(position="*i64", partial="*fp32", maximum="*fp32",
                                        mass="*fp32", out="*bf16"),
                  dict(splits=splits, padded=triton.next_power_of_2(splits)), 2, 3)


if __name__ == "__main__":
    main()
