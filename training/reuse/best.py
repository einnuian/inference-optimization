"""Reference for on-device best-first search and the shortest worst-case path layout."""
from __future__ import annotations

import heapq

import torch

from .fork import Packed


def reference(logp, rows=15):
    """Expand the highest-mass pending edge. Break ties by parent, then lane index."""
    # A 63-candidate tree and its anchor fit in a 64-row verification.
    if (logp.ndim != 4 or logp.shape[-2:] != (16, 16) or not 1 <= rows <= 63
            or logp.size(0) < 1 or logp.size(1) not in (7, 11, 15, 23, 31)
            or not torch.isfinite(logp).all() or (logp > 0).any()):
        raise ValueError("Expect a finite table of log probabilities")
    n, d = logp.shape[:2]
    batch = torch.arange(n, device=logp.device)
    todo = logp.new_full((n, rows, 16), -torch.inf)
    todo[:, 0] = logp[:, 0, 0]
    data = batch.new_zeros((3, n, rows+1))
    lane, depth, parent = data.unbind(0)
    ancestry = torch.eye(rows+1, dtype=torch.bool, device=logp.device).repeat(n, 1, 1)
    for j in range(1, rows+1):
        value, which = todo.flatten(1).max(-1)
        source, token = which//16, which%16
        step = depth[batch, source]+1
        lane[:, j], depth[:, j], parent[:, j] = token, step, source
        ancestry[:, j] |= ancestry[batch, source]
        if j == rows:
            break
        todo[batch, source, token] = -torch.inf
        next_edge = logp[batch, step.clamp_max(d-1), token]
        todo[:, j] = (value[:, None]+next_edge).masked_fill(step[:, None] == d, -torch.inf)
    return Packed(lane[:, 1:], depth[:, 1:], ancestry[:, 1:, 1:], parent[:, 1:])


def four_reference(logp, rows=31):
    """Expand four children of four parents per level, then pack by path mass.

    This breadth-first construction deliberately differs from the GPU's lazy
    search. A path score never increases, so the final packing can start from
    the root. Resolve ties by packed parent, then successor lane, in both paths.
    """
    if (rows != 31 or logp.ndim != 4 or logp.shape[-2:] != (16, 16)
            or logp.shape[1] not in (7, 15, 23, 31) or logp.shape[0] == 0
            or not torch.isfinite(logp).all() or (logp > 0).any()):
        raise ValueError("Expected finite nonpositive transition scores for a 31-node tree")
    data = torch.empty((3, len(logp), rows), dtype=torch.long)
    visible = torch.zeros((len(logp), rows, rows), dtype=torch.bool)
    for b, scores in enumerate(logp.cpu()):
        # Keep the candidate pool, including leaves whose descendants get pruned.
        level = [((), 0.)]
        pool = {}
        for grid in scores:
            candidates = []
            for path, value in level:
                mass = grid[path[-1] if path else 0] + value
                lanes = mass.argsort(descending=True, stable=True)[:4].tolist()
                pool[path] = [(path+(k,), mass[k].item()) for k in lanes]
                candidates.extend(pool[path])
            level = sorted(candidates, key=lambda item: -item[1])[:4]
        edges = []
        def expose(path, parent):
            for child, value in pool.get(path, ()):
                heapq.heappush(edges, (-value, parent, child[-1], child))
        expose((), 0)
        for j in range(rows):
            _, parent, lane, path = heapq.heappop(edges)
            data[:, b, j] = torch.tensor([lane, len(path), parent])
            if parent:
                visible[b, j].copy_(visible[b, parent-1])
            visible[b, j, j] = True
            expose(path, j+1)
    lanes, depth, parents = data.to(logp.device).unbind(0)
    return Packed(lanes, depth, visible.to(logp.device), parents)


def search_tree(scores, rows, *, four=False):
    """Keep the same tie order for the GPU graph and the CPU reference."""
    if scores.is_cuda:
        from .best_kernel import search
        return search(scores, rows=rows, four=four)
    return (four_reference if four else reference)(scores.float().log_softmax(-1), rows)


def layout(parents):
    """Order rows to minimize the maximum count of contiguous runs along any path.

    Only one child can immediately follow its parent. If a subtree requires
    more runs than all its siblings, extend the parent into that subtree.
    Otherwise at least one maximum child begins a new run. A depth-first
    traversal with this child order achieves that lower bound.
    """
    kids = [[] for _ in range(len(parents)+1)]
    for i, parent in enumerate(parents, 1):
        if not 0 <= parent < i:
            raise ValueError("Parent must already exist")
        kids[parent].append(i)
    count = [1]*len(kids)
    seq = []
    for u in reversed(range(len(count))):
        order = kids[u]
        order.sort(key=lambda x: -count[x])
        if order:
            count[u] = count[order[0]]
            if len(order) > 1 and count[order[1]] == count[u]:
                count[u] += 1
    stack = [0]
    while stack:
        u = stack.pop()
        seq.append(u)
        stack.extend(reversed(kids[u]))
    return count[0], seq


def audit(tree, logp, *, four=False):
    """Check every edge, sibling and ancestor under the actual transition values."""
    expected = (four_reference if four else reference)(logp.cpu(), tree.parent.size(1))
    for key in ("lane", "depth", "parent", "visible"):
        if not torch.equal(getattr(tree, key).cpu(), getattr(expected, key)):
            raise ValueError(f"Best-first search changed {key}")
    return expected
