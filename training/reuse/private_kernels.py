"""Run the same 32-row tree attention on independent Qwen cache banks."""
import torch
import triton
import triton.language as tl

from .ordered import _combine, _partial_unit
from .rotate_cache import _cache


@triton.jit
def _owner_offset(owner_bits, request, owner_stride: tl.constexpr):
    owner = (owner_bits >> (2*request)) & 3
    return owner.to(tl.int64)*owner_stride


@triton.jit
def _private_cache(q, k, v, qw, kw, cos, sin, slots, output, key, value,
                   owner_bits, capacity: tl.constexpr, eps: tl.constexpr, owner_stride: tl.constexpr):
    # The projections and slot indices already use the global row number.
    request = tl.program_id(0)//(40*32)
    offset = _owner_offset(owner_bits, request, owner_stride)
    _cache(q, k, v, qw, kw, cos, sin, slots, output, key+offset, value+offset, capacity, eps)


@triton.jit
def _private_partial(q, k, v, position, route, output, maximum, mass,
                     owner_bits, capacity: tl.constexpr, owner_stride: tl.constexpr):
    # Each group of eight units sees its own root, logical paths and partials.
    request = tl.program_id(2)//8
    unit = tl.program_id(2)%8
    offset = _owner_offset(owner_bits, request, owner_stride)
    row = request*32
    start = row*32*(capacity//64)
    _partial_unit(q+row*4096, k+offset, v+offset, position+row, route+row*32,
                  output+start*128, maximum+start, mass+start, 32, capacity, True, True, unit)


def attend(q, k, v, attn, cos, sin, slots, key, value, positions, route, owners):
    """Use one layer of a contiguous [4, layers, 2, 1, 8, capacity, 128] bank.

    Concatenate the inputs in owner order. Each request supplies 32 valid
    slots and its own 32-by-32 matrix of physical routes from paired_qwen.layout.
    """
    if (type(owners) is not tuple or not 2 <= len(owners) <= 4
            or any(type(i) is not int or not 0 <= i < 4 for i in owners)
            or len(set(owners)) != len(owners)):
        raise ValueError("Use two to four distinct cache owners from 0 through 3")
    n = 32*len(owners)
    qw, kw = attn.q_norm.weight, attn.k_norm.weight
    eps = attn.q_norm.variance_epsilon
    dense = (q, k, v, qw, kw, cos, sin)
    if (not q.is_cuda or q.shape != (1, n, 4096) or k.shape != (1, n, 1024) or v.shape != k.shape
            or qw.shape != (128,) or kw.shape != qw.shape or eps != attn.k_norm.variance_epsilon
            or cos.shape != (1, 1, n, 128) or sin.shape != cos.shape
            or any(t.dtype != torch.bfloat16 or t.device != q.device or not t.is_contiguous()
                   for t in dense)):
        raise ValueError("Use contiguous BF16 Qwen projections, scales and rotations on one GPU")
    if (slots.shape != (n,) or positions.shape != (n,) or route.shape != (n, 32)
            or any(t.dtype != torch.long or t.device != q.device or not t.is_contiguous()
                   for t in (slots, positions, route))):
        raise ValueError("Use contiguous slot, position and route indices for each tree")
    if (key.ndim != 5 or key.shape != value.shape or key.shape[:3] != (4, 1, 8)
            or key.shape[4] != 128 or key.shape[3] < 64 or key.shape[3] % 64
            or any(t.dtype != torch.bfloat16 or t.device != q.device or not t[0].is_contiguous()
                   for t in (key, value))):
        raise ValueError("Use four aligned BF16 Qwen cache banks on the same GPU")
    capacity = key.shape[3]
    owner_stride = key.stride(0)
    plane = 8*capacity*128
    if (owner_stride < 2*plane or owner_stride % (2*plane) or value.stride(0) != owner_stride
            or value.data_ptr() - key.data_ptr() != plane*key.element_size()):
        raise ValueError("Select adjacent key and value planes from the same layer in every bank")

    # Keep the packed owner order a runtime scalar even when the low bits encode 1.
    owner_bits = 256 + sum(owner << (2*j) for j, owner in enumerate(owners))
    query = torch.empty_like(q)
    _private_cache[(n*40,)](q, k, v, qw, kw, cos, sin, slots, query, key, value,
                            owner_bits, capacity, eps, owner_stride, num_warps=1, enable_fp_fusion=False)
    splits = capacity//64
    maximum = q.new_empty((n*32, splits), dtype=torch.float32)
    mass = torch.empty_like(maximum)
    output = maximum.new_empty((n*32, splits, 128))
    result = torch.empty_like(q)
    _private_partial[(splits+8, 8, n//4)](
        query, key, value, positions, route, output, maximum, mass,
        owner_bits, capacity, owner_stride,
        num_warps=4, num_stages=2, enable_fp_fusion=False)
    _combine[(n*32,)](positions, output, maximum, mass, result, splits, triton.next_power_of_2(splits),
                      num_warps=2, enable_fp_fusion=False)
    return result
