"""Best-first prefix search on one 16-by-16 conditional grid per depth.

Keep 16 pending children for every selected node, including the anchor.
The index of a pending edge encodes its parent and successor. The visibility
bitset travels with the edge, so the search needs no second tree traversal.
"""
import torch
import triton
import triton.language as tl

from .fork import Packed


@triton.jit
def _search(logp, lanes, depth, mask, parents,
            steps: tl.constexpr, rows: tl.constexpr, cap: tl.constexpr, four: tl.constexpr):
    batch = tl.program_id(0)
    base = batch*steps*256
    edge = tl.arange(0, cap)
    lane = edge % 16
    # The highest occupied bit is at most 62. Keeping it below the sign
    # bit lets the reduction pick a single non-negative path against zeros.
    if rows > 31:
        bits = tl.zeros((cap,), tl.int64)
        one = tl.full((), 1, tl.int64)
        col = tl.arange(0, 64)
    else:
        bits = tl.zeros((cap,), tl.int32)
        one = tl.full((), 1, tl.int32)
        col = tl.arange(0, 32)
    level = tl.full((cap,), 1, tl.int32)
    scores = tl.load(logp+base+lane, mask=edge < 16, other=-float("inf"))
    if four:
        siblings = tl.zeros((cap,), tl.int32)
        counts = tl.zeros((32,), tl.int32)
    # Assign edge numbers in order of parent creation, then by candidate
    # index. This also settles ties between equally probable continuations.
    for j in range(rows):
        top = tl.argmax(scores, axis=0, tie_break_left=True)
        chosen = edge == top
        value = tl.max(scores, axis=0)
        d = tl.max(tl.where(chosen, level, 0), axis=0)
        path = tl.max(tl.where(chosen, bits, 0), axis=0) | (one << j)
        dest = batch*rows + j
        tl.store(lanes+dest, top%16)
        tl.store(depth+dest, d)
        tl.store(parents+dest, top//16)
        tl.store(mask+dest*rows+col, (path >> col) & 1, mask=col < rows)
        fresh = (edge//16 == j+1) & (d < steps)
        if four:
            # Log probabilities are nonpositive. The first four pops from
            # each level are exactly the four parents a breadth-first beam
            # would expand. Stop exposing siblings after its fourth child.
            siblings += (edge//16 == top//16).to(tl.int32)
            chosen = chosen | (siblings >= 4)
            at_depth = tl.arange(0, 32) == d
            counts += at_depth.to(tl.int32)
            fresh = fresh & (tl.sum(tl.where(at_depth, counts, 0), 0) <= 4)
        code = base + d*256 + (top%16)*16 + lane
        delta = tl.load(logp+code, mask=fresh, other=-float("inf"))
        scores = tl.where(chosen, -float("inf"), scores)
        scores = tl.where(fresh, value+delta, scores)
        level = tl.where(fresh, d+1, level)
        bits = tl.where(fresh, path, bits)


def from_logp(logp, rows=15, *, four=False):
    if four and rows != 31:
        raise ValueError("Four-parent control requires 31 packed nodes")
    if (not logp.is_cuda or not logp.is_contiguous() or logp.dtype != torch.float32
            or logp.ndim != 4 or logp.shape[2:] != (16, 16) or logp.size(0) < 1
            or logp.size(1) not in (7, 11, 15, 23, 31) or rows not in (7, 15, 31, 47, 63)):
        raise ValueError("Expected a contiguous CUDA FP32 transition grid")
    n, d = logp.shape[:2]
    lane, depth, parent = torch.empty((3, n, rows), device=logp.device, dtype=torch.long).unbind(0)
    visible = torch.empty((n, rows, rows), device=logp.device, dtype=torch.bool)
    _search[(n,)](logp, lane, depth, visible, parent, d, rows, triton.next_power_of_2(rows*16), four,
                  num_warps=1, num_stages=1, enable_fp_fusion=False)
    return Packed(lane, depth, visible, parent)


def search(scores, rows=15, *, four=False):
    return from_logp(scores.float().log_softmax(-1).contiguous(), rows, four=four)
