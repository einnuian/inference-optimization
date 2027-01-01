"""Decode attention with fixed logical key order for both chains and trees.

A 64-token tile always covers the same *absolute* positions. A tree may
store siblings between a node and its parent. Remap only that last part of
the prefix. Each output dot product and softmax sees its keys in sequence
order, independent of the other proposals in the block.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(q, k, v, position, route, output, maximum, mass,
             rows: tl.constexpr, capacity: tl.constexpr, routed: tl.constexpr, shared: tl.constexpr):
    _partial_unit(q, k, v, position, route, output, maximum, mass,
                  rows, capacity, routed, shared, tl.program_id(2))


@triton.jit
def _partial_unit(q, k, v, position, route, output, maximum, mass,
                  rows: tl.constexpr, capacity: tl.constexpr, routed: tl.constexpr,
                  shared: tl.constexpr, unit):
    tile = tl.program_id(0)
    group = tl.program_id(1)
    d = tl.arange(0, 128)
    lane = tl.arange(0, 16)
    if shared:
        # The common past ends on an absolute tile boundary. A 64-row
        # proposal can then touch at most two tiles with routed keys.
        task = tile
        full = capacity//64
        boundary = tl.load(position).to(tl.int32)//64
        tail = task >= full
        route_row = unit*4 + (task + 4 - full%4)%4
        tile = tl.where(tail, boundary+(task-full)//4, task)
        row = tl.where(tail, route_row, unit*4+lane//4)
        live = (task < full) | (lane < 4)
        stop = tl.where(tail, tl.load(position+route_row), boundary*64-1)
    elif routed:
        route_row = unit
        # All four heads in this program read the same ancestral path.
        row = unit + lane*0
        live = lane < 4
        stop = tl.load(position + unit)
    else:
        # Contiguous history can share the same KV tile over four queries.
        row = unit*4 + lane//4
        live = row < rows
        stop = tl.load(position + tl.minimum(unit*4+3, rows-1))
    if tile*64 <= stop:
        key = tile*64+tl.arange(0, 64)
        physical = key
        if routed:
            base = tl.load(position)
            lookup = tl.load(route+route_row*rows+(key-base), mask=(key >= base) & (key <= stop), other=0)
            physical = tl.where(key >= base, lookup, key).to(tl.int32)
        head = group*4+lane%4
        rid = row*32+head
        qv = tl.load(q+rid[:, None]*128+d[None, :], mask=live[:, None], other=0.)
        kv = (group*capacity+physical[:, None])*128+d[None, :]
        visible = (key <= stop) & (physical < capacity)
        keys = tl.load(k+kv, mask=visible[:, None], other=0.)
        values = tl.load(v+kv, mask=visible[:, None], other=0.)
        score = tl.dot(qv, tl.trans(keys)) * 0.12751743082459868
        end = tl.load(position+row, mask=live, other=-1)
        allowed = key[None, :] <= end[:, None]
        score = tl.where(allowed, score, -float("inf"))
        mx = tl.max(score, 1)
        weights = tl.exp2(score - tl.where(end >= tile*64, mx, 0.)[:, None])
        denom = tl.sum(weights, 1)
        numer = tl.dot(weights.to(tl.bfloat16), values)
        dest = rid*(capacity//64)+tile
        write = live & (end >= tile*64)
        tl.store(maximum+dest, mx, mask=write)
        tl.store(mass+dest, denom, mask=write)
        tl.store(output+dest[:, None]*128+d[None, :], numer, mask=write[:, None])


@triton.jit
def _combine(position, partial, maximum, mass, out, splits: tl.constexpr, padded: tl.constexpr):
    row = tl.program_id(0)
    end = tl.load(position + row//32)
    tile = tl.arange(0, padded)
    valid = tile*64 <= end
    idx = row*splits + tile
    d = tl.arange(0, 128)
    mx = tl.load(maximum+idx, mask=valid, other=-float("inf"))
    z = tl.load(mass+idx, mask=valid, other=0.)
    y = tl.load(partial+idx[:, None]*128+d[None, :], mask=valid[:, None], other=0.)
    scale = tl.exp2(mx - tl.max(mx, 0))
    denom = tl.sum(z*scale, 0)
    x = tl.sum(y*scale[:, None], 0)/denom
    tl.store(out+row*128+d, x)


def chronological(query, key, value, position, route=None, *, shared=False):
    b, h, n, width = query.shape
    cap = key.shape[-2]
    if (b != 1 or h != 32 or not 1 <= n <= 64 or width != 128 or cap % 64
            or key.shape != (1, 8, cap, 128) or key.shape != value.shape
            or not key.is_contiguous() or not value.is_contiguous()
            or any(t.dtype != torch.bfloat16 for t in (query, key, value))
            or position.dtype != torch.long or position.shape != (n,) or not position.is_contiguous()
            or (route is not None and (route.shape != (n, n) or not route.is_contiguous()
                                       or route.dtype != torch.long))):
        raise ValueError("Expected contiguous Qwen3-8B KV and one logical position per query")
    x = query.transpose(1, 2).contiguous()
    splits = cap//64
    maximum = query.new_empty((n*32, splits), dtype=torch.float32)
    mass = torch.empty_like(maximum)
    output = maximum.new_empty((n*32, splits, 128))
    y = torch.empty_like(x)
    routed = route is not None
    if shared and (not routed or n not in (8, 16, 32, 48, 64)):
        raise ValueError("Use shared tiles with a packed 8-, 16-, 32-, 48- or 64-row tree")
    grid = (splits+8, 8, n//4) if shared else (splits, 8, n if routed else triton.cdiv(n, 4))
    _partial[grid](x, key, value, position, route if routed else position, output, maximum, mass,
                   n, cap, routed, shared, num_warps=4, num_stages=2, enable_fp_fusion=False)
    _combine[(n*32,)](position, output, maximum, mass, y, splits, triton.next_power_of_2(splits),
                      num_warps=2, enable_fp_fusion=False)
    return y
