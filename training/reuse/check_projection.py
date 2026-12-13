"""Compile every grouped Qwen projection size for Ampere and Ada without reserving a GPU."""
from triton import compile as triton_compile
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from .group_kernels import _grouped


def check_cache(cc):
    from .rotate_cache import _cache
    signature = {k: "*bf16" for k in _cache.arg_names[:-2]}
    signature["slots"] = "*i64"
    signature.update(capacity="constexpr", eps="constexpr")
    const = dict(capacity=2304, eps=1e-6)
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(11)}
    source = ASTSource(_cache, signature=signature, constexprs=const, attrs=attrs)
    kernel = triton_compile(source, target=GPUTarget("cuda", cc, 32),
                            options=dict(num_warps=1, enable_fp_fusion=False))
    if not kernel.asm["cubin"]:
        raise RuntimeError("Missing cache kernel")
    print("CACHE", cc, len(kernel.asm["cubin"]), flush=True)


def check():
    for cc in (86, 89):
        check_cache(cc)
        for rows in (16, 32):
            for widths, parts in [((4096, 1024, 1024), 4), ((12288, 12288, 0), 1)]:
                const = dict(n0=widths[0], n1=widths[1], n2=widths[2], k=4096, parts=parts, bm=rows)
                signature = dict(x="*bf16", w0="*bf16", w1="*bf16", w2="*bf16",
                                 out="*fp32" if parts == 4 else "*bf16", rows="i32")
                signature.update({k: "constexpr" for k in const})
                attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
                source = ASTSource(_grouped, signature=signature, constexprs=const, attrs=attrs)
                kernel = triton_compile(source, target=GPUTarget("cuda", cc, 32),
                                        options=dict(num_warps=4, num_stages=3))
                ptx = kernel.asm["ptx"]
                if "mma.sync" not in ptx or "bf16" not in ptx or not kernel.asm["cubin"]:
                    raise ValueError("Missing BF16 tensor-core instructions")
                print("COMPILED", cc, rows, widths, parts, len(kernel.asm["cubin"]), flush=True)


if __name__ == "__main__":
    check()
