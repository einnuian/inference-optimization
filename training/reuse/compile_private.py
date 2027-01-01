"""Compile both attention schedules for Qwen3-8B without a GPU allocation."""
import triton

from .compile_ordered import check
from .ordered import _combine, _partial
from .packet_layout import CAPACITY
from .private_kernels import _private_cache, _private_partial
from .rotate_cache import _cache


def main():
    # All active subsets use the same kernels. The grid and owner bits vary at runtime.
    stride = 36*2*8*CAPACITY*128
    cache = dict(q="*bf16", k="*bf16", v="*bf16", qw="*bf16", kw="*bf16", cos="*bf16",
                 sin="*bf16", slots="*i64", output="*bf16", key="*bf16", value="*bf16")
    partial = dict(q="*bf16", k="*bf16", v="*bf16", position="*i64", route="*i64",
                   output="*fp32", maximum="*fp32", mass="*fp32")
    combine = dict(position="*i64", partial="*fp32", maximum="*fp32", mass="*fp32", out="*bf16")
    for arch in (86, 89, 90):
        check(arch, _cache, cache, dict(capacity=CAPACITY, eps=1e-6), 1, 3)
        check(arch, _private_cache, dict(cache, owner_bits="i32"),
              dict(capacity=CAPACITY, eps=1e-6, owner_stride=stride), 1, 3)
        for rows, tree in ((1, False), (32, True)):
            check(arch, _partial, partial, dict(rows=rows, capacity=CAPACITY, routed=tree, shared=tree), 4, 2)
        check(arch, _private_partial, dict(partial, owner_bits="i32"),
              dict(capacity=CAPACITY, owner_stride=stride), 4, 2)
        check(arch, _combine, combine,
              dict(splits=CAPACITY//64, padded=triton.next_power_of_2(CAPACITY//64)), 2, 3)


if __name__ == "__main__":
    main()
