"""Give each RMS reduction the same Triton program across decode widths."""
import torch
import triton
import triton.language as tl


@triton.jit
def _normalize(x, w, y, eps: tl.constexpr, width: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, width)
    a = tl.load(x+row*width+col).to(tl.float32)
    norm = tl.rsqrt(tl.sum(a*a, 0)/width+eps)
    # Preserve Qwen3's cast before multiplication by the learned scale.
    z = (a*norm).to(tl.bfloat16)
    tl.store(y+row*width+col, z*tl.load(w+col))


@triton.jit
def _activation(x, up, y, block: tl.constexpr):
    i = tl.program_id(0)*block+tl.arange(0, block)
    v = tl.load(x+i).to(tl.float32)
    z = (v/(1.+tl.exp(-v))).to(tl.bfloat16)
    tl.store(y+i, z*tl.load(up+i))


def rms(x, layer):
    n = x.size(-1)
    if (n not in (128, 4096) or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or layer.weight.shape != (n,) or layer.weight.dtype != x.dtype):
        raise ValueError("Unsupported normalization layout")
    out = torch.empty_like(x)
    _normalize[(x.numel()//n,)](x, layer.weight, out, layer.variance_epsilon, n,
                                  num_warps=1 if n == 128 else 4, enable_fp_fusion=False)
    return out


def activated(x, up):
    if (x.shape != up.shape or x.numel() % 512 or x.dtype != torch.bfloat16
            or up.dtype != x.dtype or not x.is_contiguous() or not up.is_contiguous()):
        raise ValueError("Unsupported activation layout")
    out = torch.empty_like(x)
    _activation[(x.numel()//512,)](x, up, out, 512, num_warps=4, enable_fp_fusion=False)
    return out
