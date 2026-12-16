"""Compile the concurrent evaluation shapes on a CPU worker."""
from __future__ import annotations

from .compile_kernels import main as products
from .compile_ordered import _combine, _partial, check
from .packet_layout import CAPACITY, LAYOUTS


def main():
    products()
    for arch in (86, 89, 90):
        signature = dict(q="*bf16", k="*bf16", v="*bf16", position="*i64", route="*i64",
                         output="*fp32", maximum="*fp32", mass="*fp32")
        for n, tree in LAYOUTS:
            check(arch, _partial, signature,
                  dict(rows=n, capacity=CAPACITY, routed=tree, shared=tree), 4, 2)
        check(arch, _combine, dict(position="*i64", partial="*fp32", maximum="*fp32",
                                    mass="*fp32", out="*bf16"),
              dict(splits=CAPACITY//64, padded=64), 2, 3)


if __name__ == "__main__":
    main()
