"""Qwen3 projection kernels with the same tiles and FP32 reductions as matmul.py."""
import torch
import triton
import triton.language as tl

from .matmul import _sum_parts


@triton.jit
def _grouped(x, w0, w1, w2, out, rows, n0: tl.constexpr, n1: tl.constexpr,
             n2: tl.constexpr, k: tl.constexpr, parts: tl.constexpr, bm: tl.constexpr):
    tile, part = tl.program_id(0), tl.program_id(1)
    # The output is [part, projection, row, column] with varying column counts.
    start = tile * 64
    if start < n0:
        w = w0
        col0 = start
        width = n0
        base = 0
    else:
        if start < n0 + n1:
            w = w1
            col0 = start - n0
            width = n1
            base = n0
        else:
            w = w2
            col0 = start - n0 - n1
            width = n2
            base = n0 + n1
    row = tl.arange(0, bm)
    col = col0 + tl.arange(0, 64)
    part_k = k // parts
    acc = tl.zeros((bm, 64), dtype=tl.float32)
    for j in range(0, part_k, 64):
        inner = part*part_k + j + tl.arange(0, 64)
        a = tl.load(x+row[:, None]*k+inner[None, :], mask=row[:, None] < rows, other=0.)
        b = tl.load(w+col[:, None]*k+inner[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    offset = (part*(n0+n1+n2) + base)*rows + row[:, None]*width + col[None, :]
    tl.store(out+offset, acc, mask=row[:, None] < rows)


def project(x, weights, rows, widths, parts):
    size = rows * sum(widths)
    result = x.new_empty((size,))
    tmp = result if parts == 1 else x.new_empty((parts, size), dtype=torch.float32)
    w2 = weights[-1]
    n2 = widths[2] if len(widths) == 3 else 0
    _grouped[(sum(widths)//64, parts)](
        x, weights[0], weights[1], w2, tmp, rows, widths[0], widths[1], n2, x.size(-1),
        parts, 16 if rows <= 16 else 32, num_warps=4, num_stages=3)
    if parts == 4:
        _sum_parts[(size//256,)](tmp, result, size, 256)
    return result
