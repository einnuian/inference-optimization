"""Form a conditional transition grid from a first-order Markov drafter.

The parallel shortlist uses one provisional predecessor per position. The
recursive control builds a list around each full-vocabulary greedy step.
Neither version reads any verifier prediction beyond the current anchor.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .compact import Transition, rms
from .decode import slot_bias
from .fork import pack
from .tree_shapes import (
    BEST_TREES as BEST_TREES,
    EXTENDED_TREES as EXTENDED_TREES,
    MTP_TREES as MTP_TREES,
    TREE_SHAPES as TREE_SHAPES,
)
from .wide import prefix_maps


@dataclass
class Grid:
    candidates: torch.Tensor
    scores: torch.Tensor

    def chain(self):
        lane = prefix_maps(self.scores.argmax(-1))
        return self.candidates.gather(-1, lane).squeeze(-1)

    def tree(self, rows=15, keep=0, *, path_order=True):
        return pack(self.scores, rows, alternatives=2, keep=keep, path_order=path_order)


def factors(head, predecessors):
    """Recover the actual low-rank predecessor codes and output rows of either head."""
    if isinstance(head, Transition):
        if hasattr(head, "factors"):
            return head.factors(predecessors)
        net = head.model
        return rms(net.bias_in(rms(head.embed(predecessors)))), net.bias_out.weight
    if head.markov_head_type != "vanilla" or getattr(head.markov_w2, "bias", None) is not None:
        raise ValueError("Requires a bias-free first-order correction")
    return head.markov_w1(predecessors), head.markov_w2.weight


def shortlist(logits, k):
    """Include argmax even if topk chooses another representative of a tie."""
    if not 3 <= k <= logits.shape[-1]:
        raise ValueError("Need a winner and two distinct alternatives")
    chosen = logits.topk(k, dim=-1).indices
    winner = logits.argmax(-1, keepdim=True)
    last = torch.where((chosen == winner).any(-1, keepdim=True), chosen[..., -1:], winner)
    return torch.cat([chosen[..., :-1], last], -1).sort(-1).values


def propose(head, base, anchor, mode, k=16):
    """Score each shortlisted successor under every shortlisted predecessor."""
    n, d, v = base.shape
    if d < 1 or anchor.shape != (n,) or head is None or head.markov_head_type != "vanilla":
        raise ValueError("Expected dense base scores and a first-order head")
    if mode == "parallel":
        # Every provisional ID comes from the current block's base distribution.
        source = torch.cat([anchor[:, None], base[:, :-1].argmax(-1)], 1)
        hint = base + head.compute_step_bias(source.reshape(-1), None).view(n, d, v)
    elif mode == "recursive":
        seq, hints = [], []
        previous = anchor
        for slot, scores in enumerate(base.unbind(1)):
            seq.append(previous)
            conditional = scores + slot_bias(head, previous, slot)
            hints.append(conditional)
            previous = conditional.argmax(-1)
        source, hint = torch.stack(seq, 1), torch.stack(hints, 1)
    else:
        raise ValueError(mode)
    candidates = shortlist(hint, k)
    prev = torch.cat([anchor[:, None, None].expand(n, 1, k), candidates[:, :-1]], 1)
    codes, w = factors(head, prev)
    chosen = w.index_select(0, candidates.reshape(-1)).view(n, d, k, -1)
    logits = base.gather(-1, candidates).unsqueeze(2) + codes @ chosen.transpose(-2, -1)
    # Keep the actual dense score when the guessed predecessor was the one used.
    # A small matrix product can round differently from a full-vocabulary product.
    exact = hint.gather(-1, candidates).unsqueeze(2)
    logits = torch.where((prev == source[:, :, None]).unsqueeze(-1), exact, logits)
    return Grid(candidates, logits.float())


class MarkovTree:
    """Shared by the released DSpark checkpoint and the compact drafter."""
    def __init__(self, mode, rows=15):
        if mode not in ("recursive", "parallel", "best") or rows not in (7, 15, 31):
            raise ValueError(mode)
        self.mode, self.tree, self.rows = mode, None, rows
        self.divisor = 1.

    def select(self, head, scores, anchor):
        mode = "recursive" if self.mode == "best" else self.mode
        grid = propose(head, scores, anchor, mode)
        self.grid = grid
        if self.mode == "best":
            from .best import search_tree
            ranking = grid.scores if self.divisor == 1. else grid.scores.float()/self.divisor
            self.tree = search_tree(ranking, self.rows)
        else:
            self.tree = grid.tree(self.rows)
        return self.tree.tokens(grid.candidates)
