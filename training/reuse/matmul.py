"""A row-independent BF16 matrix product for the controlled Qwen verifier.

Use identical tensor-core K tiles and the same reduction tree for 1 to 128 rows.
No padding tokens enter the model. Zero lanes exist only within an MMA tile.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _dot(x, w, out, rows, n: tl.constexpr, k: tl.constexpr, parts: tl.constexpr,
         bn: tl.constexpr, bk: tl.constexpr, bm: tl.constexpr, interleave: tl.constexpr):
    tile, part = tl.program_id(0), tl.program_id(1)
    if interleave:
        # Adjacent programs share a weight tile and cover the two row tiles.
        row_tile = tile % 2
        tile = tile // 2
    else:
        row_tile = tl.program_id(2)
    row = row_tile*bm + tl.arange(0, bm)
    col = tile*bn + tl.arange(0, bn)
    part_k = k // parts
    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for j in range(0, part_k, bk):
        inner = part*part_k+j+tl.arange(0, bk)
        a = tl.load(x+row[:, None]*k+inner[None, :], mask=row[:, None] < rows, other=0.)
        b = tl.load(w+col[:, None]*k+inner[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    off = (part*rows + row[:, None])*n + col[None, :]
    tl.store(out+off, acc, mask=row[:, None] < rows)


@triton.jit
def _sum_parts(x, out, size, block: tl.constexpr):
    i = tl.program_id(0)*block + tl.arange(0, block)
    a = tl.load(x+i)
    b = tl.load(x+size+i)
    c = tl.load(x+2*size+i)
    d = tl.load(x+3*size+i)
    tl.store(out+i, (a+b)+(c+d))


def linear(x, layer, *, interleave=False, wide=False):
    """Apply a frozen, bias-free Qwen3 projection during decode only."""
    if type(wide) is not bool or type(interleave) is not bool or wide and interleave:
        raise ValueError("Select at most one alternate projection schedule")
    w = layer.weight
    n, k = w.shape
    m = x.numel() // k
    if (layer.bias is not None or x.dtype != torch.bfloat16 or w.dtype != x.dtype
            or not w.is_contiguous() or not 1 <= m <= 128 or x.shape[-1] != k
            or k % 256 or n % 64 or (n < 8192 and n % 256)):
        raise ValueError("Unsupported matrix geometry in fixed-tile Qwen3")
    x = x.contiguous()
    parts = 1 if n >= 8192 else 4
    result = x.new_empty((*x.shape[:-1], n))
    tmp = result if parts == 1 else x.new_empty((parts, m, n), dtype=torch.float32)
    bm = 16 if m <= 16 else (32 if m <= 32 else 64)
    # Keep the small key/value grid at two 64-row tiles for parallelism.
    # The other projections have at least 192 programs even after folding.
    folded = wide and m > 64 and n >= 4096
    if folded:
        bm = 128
    paired = interleave and m > 64
    grid = (2*(n//64), parts, 1) if paired else (n//64, parts, triton.cdiv(m, bm))
    _dot[grid](x, w, tmp, m, n, k, parts, 64, 64, bm, paired, num_warps=8 if folded else 4, num_stages=3)
    if parts == 4:
        _sum_parts[(m*n//256,)](tmp, result, m*n, 256)
    return result
