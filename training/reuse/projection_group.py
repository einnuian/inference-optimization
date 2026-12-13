"""Schedule independent Qwen projections in one grid without copying the weights.

Each program owns one projection's output tile. All threads in a program read
the same weight matrix. The result stores complete projections consecutively so
that the normalizer and activation kernels still receive contiguous tensors.
"""
from __future__ import annotations

import torch


def geometry(x, layers):
    if len(layers) not in (2, 3) or x.ndim < 2 or x.shape[-1] == 0:
        raise ValueError("Expected two or three matrix projections")
    k = x.shape[-1]
    rows = x.numel() // k
    if x.dtype != torch.bfloat16 or k % 256 or not 1 <= rows <= 32:
        raise ValueError("Expected one to 32 Qwen token rows in BF16")
    widths = []
    for layer in layers:
        w = layer.weight
        if (layer.bias is not None or w.ndim != 2 or w.shape[1] != k or w.shape[0] < 64
                or w.shape[0] % 64 or w.shape[0] < 8192 and w.shape[0] % 256
                or w.dtype != x.dtype or w.device != x.device or not w.is_contiguous()):
            raise ValueError("Incompatible frozen projection")
        widths.append(w.shape[0])
    splits = {4 if n < 8192 else 1 for n in widths}
    if len(splits) != 1:
        raise ValueError("All projections must use the same reduction order")
    return rows, tuple(widths), splits.pop()


def unpack(result, shape, widths):
    rows = result.numel() // sum(widths)
    return tuple(t.view(*shape, n) for t, n in zip(result.split([rows*n for n in widths]), widths))


def projected(x, *layers):
    from .group_kernels import project
    rows, widths, parts = geometry(x, layers)
    result = project(x.contiguous(), [layer.weight for layer in layers], rows, widths, parts)
    return unpack(result, x.shape[:-1], widths)
