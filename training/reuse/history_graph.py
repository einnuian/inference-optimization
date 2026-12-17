"""Fixed-shape history lookup and replacement for the single-request tree verifier."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch.nn import functional as F


class Layout(NamedTuple):
    parent: torch.Tensor
    depth: torch.Tensor
    visible: torch.Tensor


def continuation(buffer, size, ids, tree, depth, branch):
    """Return the top path to protect, breaking ties by depth, rank and recency."""
    # Each row is a possible search key. Row zero ends at the current token.
    # The first four tree nodes have depth at most four and all parents in this block.
    device, cap = buffer.device, len(buffer)
    n = 4 if branch else 0
    lengths = F.pad(tree.depth[0, :n], (1, 0))
    offset = torch.arange(8, device=device)
    pos = lengths[:, None] - offset
    query = buffer[(size-1+pos.clamp_max(0)).clamp_min(0)]
    if branch:
        visible = F.pad(tree.visible[0, :n, :n], (0, 0, 1, 0))
        ancestor = (pos[:, :, None] == lengths[None, None, 1:]) & visible[:, None, :]
        chosen = ancestor.long().argmax(-1)
        query = torch.where(pos > 0, ids[0, chosen], query)

    # Compare the eight query tokens against every preceding suffix. Position i
    # is eligible only when its successor is already part of the committed prefix.
    seq = torch.arange(cap, device=device)
    history = F.pad(buffer, (8, 0), value=-1).unfold(0, 8, 1)[:cap]
    mismatch = history[None] != query.flip(1)[:, None]
    matches = torch.where(mismatch, offset.flip(0), 8).amin(-1)
    scores = (matches*cap + seq).masked_fill(seq >= size, -1).amax(-1)
    count, source = scores//cap, scores%cap
    # Longest match first, then shortest branch. argmax keeps the first tie.
    rank = (count*5 - lengths).masked_fill((lengths > 0) & (count < 2), -1)
    index = rank.argmax(0, keepdim=True)
    prefix = lengths.index_select(0, index)
    start = source.index_select(0, index)
    extra = torch.minimum((size-start).clamp_max(4), depth-prefix)
    take = torch.where(count.index_select(0, index) > 0, prefix+extra, 0)
    relative = offset-prefix
    previous = query.index_select(0, index)[0]
    path = torch.where(relative < 0, previous[(-1-relative).clamp(0, 7)],
                       buffer[torch.minimum((start+relative).clamp_min(0), size-1)])
    return path, take


def replace(ids, tree, path, take):
    """Map every old node to its new row. Only the end of the ranking can drop out."""
    depth, parent, visible = tree.depth[0], tree.parent[0], tree.visible[0]
    row = torch.arange(1, len(depth)+1, device=ids.device)
    equal = (depth <= take) & (ids[0] == path[(depth-1).clamp_max(7)])
    common = (~visible | equal[None, :]).all(-1)
    shared = common.long().sum().view(1)
    # When the full path is already present, preserve the original row order.
    head = torch.where(shared == take, 0, take)
    move = common & (head > 0)
    mapping = torch.where(move, depth, head+(~move).long().cumsum(0))
    # A missing preimage denotes a newly copied token. The new path overwrites
    # the corresponding placeholder before the verifier reads the result.
    old = (row[:, None] == mapping[None, :]).long().argmax(-1)
    prefix = row <= head
    out = torch.where(prefix, path[(row-1).clamp_max(7)], ids[0, old])
    level = torch.where(prefix, row, depth[old])
    parents = torch.where(prefix, row-1, F.pad(mapping, (1, 0))[parent[old]])
    inherited = visible[old[:, None], old[None, :]] & ((row <= shared) | ~prefix)
    mask = torch.where(prefix[:, None], row[:, None] >= row[None, :], inherited)
    return out[None], Layout(parents[None], level[None], mask[None])


def rewrite(buffer, size, ids, tree, depth, branch):
    if (buffer.ndim != 1 or size.shape != (1,) or ids.shape not in ((1, 15), (1, 31))
            or tree.depth.shape != ids.shape or tree.parent.shape != ids.shape
            or tree.visible.shape != (*ids.shape, ids.size(1)) or depth not in (7, 11, 15)
            or buffer.dtype != torch.long or size.dtype != torch.long or ids.dtype != torch.long):
        raise ValueError("Expected a committed token buffer and one fixed-size tree")
    return replace(ids, tree, *continuation(buffer, size, ids, tree, depth, branch))


class HistoryGraph:
    """Read the static outputs of a captured draft and refresh the prefix each round."""
    @torch.inference_mode()
    def __init__(self, draft, capacity, depth, branch):
        if draft.graph is None or capacity < 1:
            raise ValueError("Capture the base tree before attaching a history lookup")
        self.ids, self.tree = draft.output, draft.refiner.tree
        self.buffer = self.ids.new_zeros(capacity)
        self.size = self.ids.new_ones(1)
        args = self.buffer, self.size, self.ids, self.tree, depth, branch
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            for _ in range(2):
                rewrite(*args)
            worker.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=worker):
                self.output = rewrite(*args)
        torch.cuda.current_stream().wait_stream(worker)

    def __call__(self, prefix, ids, tree):
        if (prefix.ndim != 1 or not 1 <= len(prefix) <= len(self.buffer)
                or self.tree is not tree or self.ids is not ids):
            raise ValueError("Changed input layout or base graph")
        self.buffer[:len(prefix)].copy_(prefix)
        self.size.fill_(len(prefix))
        self.graph.replay()
        return self.output
