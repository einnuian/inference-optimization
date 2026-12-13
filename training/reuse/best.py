"""Reference for on-device best-first search and the shortest worst-case path layout."""
from __future__ import annotations

import torch

from .fork import Packed


def reference(logp, rows=15):
    """Expand the highest-mass pending edge. Break ties by parent, then lane index."""
    # The reference can price 63 candidates offline. GPU kernels enforce
    # their own supported widths and continue to use up to 31 candidates.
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


def search_tree(scores, rows):
    """Keep the same tie order for the GPU graph and the CPU reference."""
    if scores.is_cuda:
        from .best_kernel import search
        return search(scores, rows=rows)
    return reference(scores.float().log_softmax(-1), rows)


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


def audit(tree, logp):
    """Check every edge, sibling and ancestor under the actual transition values."""
    expected = reference(logp.cpu(), tree.parent.size(1))
    for key in ("lane", "depth", "parent", "visible"):
        if not torch.equal(getattr(tree, key).cpu(), getattr(expected, key)):
            raise ValueError(f"Best-first search changed {key}")
    return expected
