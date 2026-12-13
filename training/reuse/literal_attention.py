"""Test whether a trained attention weight can also identify a literal token."""
from __future__ import annotations

import math

import torch

from .compact import rms
from .continuation import weights
from .copy_tree import accepted, paths
from .decode import decode_head
from .diagnostic import hit_length
from .mtp_tree import propose

STRENGTH = math.log(16)
MODES = ("uniform-current", "learned-current", "uniform-next", "learned-next")


def distribution(ids, attention, vocab):
    """Combine repeated token IDs before applying any score correction."""
    if (ids.ndim != 1 or attention.ndim != 3 or attention.shape[0] != 1
            or ids.numel() != attention.shape[-1] or ids.dtype != torch.long
            or not torch.isfinite(attention).all() or torch.any(attention < 0)
            or torch.any((ids < 0) | (ids >= vocab))):
        raise ValueError("Expected one confirmed token per value and nonnegative finite weights")
    # Match the learned read's bfloat16 weights. Renormalize after casting.
    values = attention.float()
    total = values.sum(dim=-1, keepdim=True)
    scale = torch.where(total > 0, total, torch.ones_like(total))
    out = values.new_zeros(1, attention.size(1), vocab)
    return out.scatter_add_(-1, ids[None, None].expand_as(attention), values/scale)


def proposals(model, wrapper, memory, prefix):
    """Use only h[0:a] and tokens 0 through a. The successor of h[a-1] is known."""
    if (model.rule != "same-row" or prefix.ndim != 1 or prefix.dtype != torch.long
            or len(prefix) <= len(memory) or not 1 <= len(memory) <= model.c.window):
        raise ValueError("Use a confirmed anchor and at most one full history window")
    anchor = prefix[-1:]
    context, late = memory.split([model.c.width, model.c.target], dim=-1)
    at = prefix.new_tensor([len(memory)])
    token = wrapper.embed(anchor)
    x, bank, valid, idx = model.mix(context, at, token)
    q, k = rms(model.query(x)), rms(model.key(rms(bank)))
    scores = q @ k.transpose(1, 2) * (model.c.rank ** -.5)
    learned = weights(scores, valid, model.rule)
    equal = weights(torch.zeros_like(scores), valid, model.rule)
    ix = idx.clamp_min(0)
    values = late[ix].masked_fill(~valid[..., None], 0)
    hidden = model.final(model.project(x)+model.gate(x).tanh()*(learned @ values))
    if not torch.equal(hidden, model(memory, at, token)):
        raise ValueError("The attention reconstruction changed the trained model")
    base = wrapper.logits(hidden)
    yield "original", base, None
    tail = prefix[-len(memory)-1:]
    for offset, label in enumerate(("current", "next")):
        ids = tail[ix[0]+offset]
        for policy, weight in (("uniform", equal), ("learned", learned)):
            mass = distribution(ids, weight, base.shape[-1])
            yield policy+"-"+label, (base.float()+STRENGTH*mass).to(base.dtype), mass


def measure(wrapper, base, anchor, truth, mass):
    if not truth or len(truth) > base.size(1):
        raise ValueError("Expected a nonempty greedy target up to the number of predicted positions")
    grid = propose(wrapper.markov_head, base, anchor, "recursive")
    guesses = grid.chain()[0].tolist()
    if guesses != decode_head(wrapper, base, anchor)[0].tolist():
        raise ValueError("Original dense chain and candidate grid disagree")
    tree = paths(grid, 31)
    if len(tree) != len(set(tree)) or len(tree) != 31:
        raise ValueError("Every tree must retain 31 distinct prefixes")
    first = 0. if mass is None else float(mass[0, 0, truth[0]])
    return dict(base=hit_length(base[0].argmax(-1).tolist(), truth),
                chain=hit_length(guesses, truth), tree15=accepted(tree[:15], truth),
                tree31=accepted(tree, truth), mass=first,
                unique_best=int(first > 0 and first == float(mass[0, 0].max())
                                and int((mass[0, 0] == first).sum()) == 1))
