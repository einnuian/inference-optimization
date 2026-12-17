"""Normalize, rotate and cache the Qwen attention inputs in one CUDA launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def _cache(q, k, v, qw, kw, cos, sin, slots, output, key, value,
           capacity: tl.constexpr, eps: tl.constexpr):
    # One warp owns one head. Match pointwise._normalize's reduction and casts.
    row = tl.program_id(0) // 40
    head = tl.program_id(0) % 40
    col = tl.arange(0, 128)
    if head < 32:
        src = q + (row*32+head)*128
        scale = qw
    else:
        src = k + (row*8+head-32)*128
        scale = kw
    x = tl.load(src + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x*x, 0)/128+eps)
    y = (x*inv).to(tl.bfloat16)
    z = (y*tl.load(scale+col)).to(tl.bfloat16)
    other = tl.gather(z, col ^ 64, axis=0)
    partner = tl.where(col < 64, -other, other).to(tl.bfloat16)
    # Eager Qwen rounds both products separately before adding them.
    left = (z*tl.load(cos+row*128+col)).to(tl.bfloat16)
    right = (partner*tl.load(sin+row*128+col)).to(tl.bfloat16)
    rotated = left+right
    if head < 32:
        tl.store(output+(row*32+head)*128+col, rotated)
    else:
        slot = tl.load(slots+row).to(tl.int32)
        offset = ((head-32)*capacity+slot)*128+col
        tl.store(key+offset, rotated)
        tl.store(value+offset, tl.load(v+(row*8+head-32)*128+col))


def cache(q, k, v, attn, cos, sin, slots, key, value):
    n = slots.numel()
    capacity = key.shape[2]
    qw, kw = attn.q_norm.weight, attn.k_norm.weight
    eps = attn.q_norm.variance_epsilon
    tensors = (q, k, v, qw, kw, cos, sin, key, value)
    if (not 1 <= n <= 64 or q.shape != (1, n, 4096) or k.shape != (1, n, 1024)
            or k.shape != v.shape or eps != attn.k_norm.variance_epsilon
            or qw.shape != (128,) or kw.shape != qw.shape or key.shape != (1, 8, capacity, 128)
            or key.shape != value.shape or cos.shape != (1, 1, n, 128) or sin.shape != cos.shape
            or slots.dtype != torch.long or slots.shape != (n,) or not slots.is_contiguous()
            or slots.device != q.device or any(t.dtype != torch.bfloat16 or not t.is_contiguous()
                                            or t.device != q.device for t in tensors)):
        raise ValueError("Expected contiguous Qwen3-8B projections, scales and cache")
    result = torch.empty_like(q)
    _cache[(n*40,)](q, k, v, qw, kw, cos, sin, slots, result, key, value, capacity, eps,
                    num_warps=1, enable_fp_fusion=False)
    return result.view(1, n, 32, 128).transpose(1, 2)
