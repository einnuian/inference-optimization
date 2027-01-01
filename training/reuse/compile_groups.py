"""Compile the concurrent evaluation shapes on a CPU worker."""
from __future__ import annotations

from .compile_kernels import main as products
from .compile_ordered import _combine, _partial, _search, check
from .packet_layout import CAPACITY, LAYOUTS, SWITCH_LAYOUTS


def main(switching=False, *, wide=False):
    import triton
    products(wide=wide)
    for arch in (86, 89, 90):
        signature = dict(q="*bf16", k="*bf16", v="*bf16", position="*i64", route="*i64",
                         output="*fp32", maximum="*fp32", mass="*fp32")
        for n, tree in (SWITCH_LAYOUTS if switching else LAYOUTS):
            check(arch, _partial, signature,
                  dict(rows=n, capacity=CAPACITY, routed=tree, shared=tree), 4, 2)
            if tree and switching:
                check(arch, _search, dict(logp="*fp32", lanes="*i64", depth="*i64",
                      mask="*i1", parents="*i64"), dict(steps=31, rows=n-1,
                      cap=triton.next_power_of_2((n-1)*16), four=False), 1, 1)
        check(arch, _combine, dict(position="*i64", partial="*fp32", maximum="*fp32",
                                    mass="*fp32", out="*bf16"),
              dict(splits=CAPACITY//64, padded=64), 2, 3)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--switching", action="store_true")
    mode.add_argument("--wide", action="store_true", help="Include 128-row projection tiles")
    args = p.parse_args()
    main(args.switching, wide=args.wide)
