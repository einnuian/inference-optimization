"""Share DSpine matrix products while every owner retains a private 31-node tree."""
from __future__ import annotations

import torch

from .draft_replay import Group
from .graphdraft import layout
from .static import attention, rotate


def private_attention(draft, layer, positions, q, k, v):
    """Write this owner's keys and values at its physical cursor before attention."""
    where, mask, cos, sin = positions
    keys, values = draft.bank[layer]
    keys.index_copy_(2, where, rotate(k, cos, sin))
    values.index_copy_(2, where, v)
    q = rotate(q, cos[:, :, -draft.width:], sin[:, :, -draft.width:])
    return attention(q, keys[:, :, :draft.capacity], values[:, :, :draft.capacity], mask).flatten(2)


def positions(draft):
    where, mask = layout(draft.pos, draft.previous, draft.count, draft.capacity, draft.pattern)
    cos, sin = (p.index_select(2, where) for p in draft.rope)
    return where, mask, cos, sin


def hidden(drafts):
    """Run the dense layers once per active subset and isolate every predecessor chain."""
    first = drafts[0]
    m, batch, width, dim = first.model, len(drafts), first.width, first.dim
    slots = [positions(d) for d in drafts]
    memory = m.hidden_norm(m.fc(torch.cat([d.features for d in drafts])))
    x = first.embed(torch.cat([d.noise for d in drafts]))
    for i, layer in enumerate(m.layers):
        a = layer.self_attn
        z = layer.input_layernorm(x)
        context = torch.cat((memory, z), dim=1)
        q = a.q_norm(a.q_proj(z).view(batch, width, -1, dim)).transpose(1, 2)
        k = a.k_norm(a.k_proj(context).view(batch, 2*width, -1, dim)).transpose(1, 2)
        v = a.v_proj(context).view(batch, 2*width, -1, dim).transpose(1, 2)
        h = [private_attention(d, i, slots[j], q[j:j+1], k[j:j+1], v[j:j+1])
             for j, d in enumerate(drafts)]
        x = x + a.o_proj(torch.cat(h))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        # The first row in each 32-row block gets its own anchor. The last row
        # of another request must never supply the predecessor message.
        updated, stashes = zip(*(d.refiner.write_layer(x[j:j+1], d.noise, i)
                                 for j, d in enumerate(drafts)), strict=True)
        x = torch.cat(updated)
    return m.norm(x), stashes


class BatchedDraft(Group):
    """Replay the active owners together, including a single 31-row head per owner."""

    policy = "graph-tree-best31-flex-shared"

    def __init__(self, states, *, fixed=True):
        super().__init__(states, shared=True, fixed=fixed)
        first = states[0]
        buffers = [t.untyped_storage().data_ptr() for d in states
                   for t in (d.noise, d.features, d.count, d.previous,
                             *(kv for layer in d.bank for kv in layer))]
        if (len(set(buffers)) != len(buffers) or first.model.training or first.head.training or first.head.bias is not None
                or any(p.requires_grad for p in first.model.parameters()) or first.head.weight.requires_grad
                or len({id(d.refiner) for d in states}) != 4
                or any(d.key != "dspine" or d.width != 32 or d.window != 32 or d.short is not None
                       or d.embed is not first.embed or d.refiner.base is not first.refiner.base
                       or d.refiner.mode != "tree-best31-flex" or d.refiner.depth != 31
                       or d.refiner.nodes is not None or d.refiner.four or d.refiner.divisor != 1.
                       or d.refiner.slot_scale is not None for d in states)):
            raise ValueError("Use the frozen 31-position DSpine backbone with four private trees")

    def forward(self, copies):
        if len(copies) == 1:
            one, = copies
            return ((one.forward(), one.refiner.tree),)
        x, stashes = hidden(copies)
        # Pack only rows 1 through 31 of each owner into the vocabulary product.
        scores = copies[0].head(x[:, 1:].contiguous())
        return tuple((d.refiner.select(score, stash, d.noise), d.refiner.tree)
                     for d, score, stash in zip(copies, scores, stashes, strict=True))
