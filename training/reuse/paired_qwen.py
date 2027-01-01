"""Share Qwen's dense projections across requests with independent attention caches.

Each request owns its absolute positions, tree, keys and values. The row
dimension is joined only for operations that never mix tokens. The one-request
tail uses the same call path with the other request absent.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .static import attention, rotate
from .tree import TreeQwen


@dataclass
class Block:
    owner: int
    tokens: torch.Tensor
    slots: torch.Tensor
    depth: torch.Tensor | None
    visible: torch.Tensor | None

    @property
    def key(self):
        return self.owner, self.tokens.size(1), self.depth is not None

    def copy_from(self, other):
        if self.key != other.key:
            raise ValueError("Captured request order or shape changed")
        self.tokens.copy_(other.tokens)
        self.slots.copy_(other.slots)
        if self.depth is not None:
            self.depth.copy_(other.depth)
            self.visible.copy_(other.visible)


def layout(bank, block, fixed):
    n = block.tokens.size(1)
    slots = block.slots
    routed = block.depth is not None
    if routed:
        positions = F.pad(block.depth[0], (1, 0)) + slots[0]
        path = F.pad(block.visible[0], (1, 0, 1, 0))
        path[:, 0] = True
        if fixed:
            # Only the current rows can have siblings between parent and child.
            route = torch.where(path, slots[None], bank.capacity).sort(-1).values
        else:
            route = (bank.all_pos[None] < slots[0]).expand(n, -1).clone()
            route.index_copy_(1, slots, path)
    else:
        positions = slots
        route = None if fixed else bank.all_pos[None] <= slots[:, None]
    cos, sin = (v.index_select(2, positions) for v in bank.pos)
    return positions, cos, sin, route


def bank_attention(bank, index, attn, block, positions, cos, sin, route, q, k, v):
    """Requests never share an attention denominator or physical row."""
    key, value = bank.bank[index]
    if bank.fixed:
        from .ordered import chronological
        from .rotate_cache import cache
        query = cache(q, k, v, attn, cos, sin, block.slots, key, value)
        return chronological(query, key, value, positions, route, shared=route is not None)
    n = block.tokens.size(1)
    q = attn.q_norm(q.view(1, n, -1, bank.width)).transpose(1, 2)
    k = attn.k_norm(k.view(1, n, -1, bank.width)).transpose(1, 2)
    key.index_copy_(2, block.slots, rotate(k, cos, sin))
    value.index_copy_(2, block.slots, v.view(1, n, -1, bank.width).transpose(1, 2))
    return attention(rotate(q, cos, sin), key, value, route)


def _separate(meta, sizes):
    def attend(i, attn, q, k, v):
        q, k, v = (x.split(sizes, 1) for x in (q, k, v))
        attended = [bank_attention(bank, i, attn, b, *args, q[j], k[j], v[j])
                    for j, (bank, b, args) in enumerate(meta)]
        return torch.cat(attended, 1).flatten(2)
    return attend


class PairedQwen:
    """Decode independent requests with optional 128-row projection support."""
    def __init__(self, target, capacity=1536, *, fixed=True, owners=2, row_limit=64):
        if type(owners) is not int or owners not in (2, 4):
            raise ValueError("Use two or four private cache banks")
        if type(row_limit) is not int or row_limit not in ((64, 128) if owners == 4 else (64,)):
            raise ValueError("The wider projection requires four private banks")
        self.row_limit = row_limit
        self.grouped_attention = None
        sample = target.get_input_embeddings().weight
        if (capacity < 64 or capacity % 64 or
                fixed and (not sample.is_cuda or sample.dtype != torch.bfloat16)):
            raise ValueError("Use aligned cache capacity and BF16 CUDA weights for fixed arithmetic")
        self.target = target
        self.fixed = fixed
        self.capacity = capacity
        self.banks = [TreeQwen(target, capacity, fixed=fixed, ordered=fixed) for _ in range(owners)]
        self.graphs = {}

    def block(self, owner, ids, start, tree=None):
        """Convert one logical cursor to storage slots before graph replay."""
        if type(owner) is not int or not 0 <= owner < len(self.banks) or ids.ndim != 2 or ids.size(0) != 1:
            raise ValueError("Use one sequence and a known cache bank")
        bank = self.banks[owner]
        n = ids.size(1)
        if (type(start) is not int or start < 1 or start+n > self.capacity
                or ids.dtype != torch.long or ids.device != bank.all_pos.device
                or n not in ((1, 8, 16, 24, 32) if tree is None else (8, 16, 32, 48, 64))):
            raise ValueError("Invalid block shape, dtype, device or cache extent")
        depth, visible = (tree.depth, tree.visible) if tree is not None else (None, None)
        if tree is not None and (
                depth.shape != (1, n-1) or visible.shape != (1, n-1, n-1)
                or depth.dtype != torch.long or visible.dtype != torch.bool
                or depth.device != ids.device or visible.device != ids.device):
            raise ValueError("Tree mask and depths must match the submitted tokens")
        return Block(owner, ids, bank.all_pos[start:start+n], depth, visible)

    @staticmethod
    def key(blocks, owners=2, row_limit=64):
        if (not 1 <= len(blocks) <= owners or len({b.owner for b in blocks}) != len(blocks)
                or any(type(b.owner) is not int or not 0 <= b.owner < owners for b in blocks)
                or sum(b.tokens.size(1) for b in blocks) > row_limit):
            raise ValueError("Use distinct cache owners within the projection limit")
        return tuple(b.key for b in blocks)

    def projection(self):
        """Choose the recorded decode product without changing shared prefill banks."""
        return self.banks[0].linear

    def step(self, blocks):
        model = self.target.model
        if self.fixed:
            from .pointwise import activated, rms
        else:
            def rms(x, norm):
                return norm(x)
        linear = self.projection()
        sizes = [b.tokens.size(1) for b in blocks]
        meta = [(self.banks[b.owner], b, layout(self.banks[b.owner], b, self.fixed)) for b in blocks]
        attend = (self.grouped_attention(meta) if len(meta) > 1 and self.grouped_attention is not None
                  else _separate(meta, sizes))
        x = model.embed_tokens(torch.cat([b.tokens for b in blocks], dim=1))
        hidden = [x]
        for i, layer in enumerate(model.layers):
            attn, mlp = layer.self_attn, layer.mlp
            norm = rms(x, layer.input_layernorm)
            q, k, v = [linear(norm, proj) for proj in (attn.q_proj, attn.k_proj, attn.v_proj)]
            context = attend(i, attn, q, k, v)
            x = x+linear(context, attn.o_proj)
            z = rms(x, layer.post_attention_layernorm)
            gate, up = linear(z, mlp.gate_proj), linear(z, mlp.up_proj)
            product = activated(gate, up) if self.fixed else mlp.act_fn(gate)*up
            x = x+linear(product, mlp.down_proj)
            hidden.append(x)
        hidden[-1] = rms(x, model.norm)
        logits = linear(hidden[-1], self.target.get_output_embeddings())
        states = zip(*(x.split(sizes, 1) for x in hidden), strict=True)
        return tuple(SimpleNamespace(logits=z, hidden_states=h)
                     for z, h in zip(logits.split(sizes, 1), states, strict=True))

    @torch.inference_mode()
    def capture(self, blocks):
        key = self.key(blocks, len(self.banks), self.row_limit)
        if not self.fixed or key in self.graphs:
            raise ValueError("Capture each shape once with fixed CUDA arithmetic")
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            # Clone each slot vector so replay never writes into bank.all_pos.
            data = tuple(Block(b.owner, b.tokens.clone(), b.slots.clone(),
                               b.depth.clone() if b.depth is not None else None,
                               b.visible.clone() if b.visible is not None else None) for b in blocks)
            for _ in range(2):
                self.step(data)
            worker.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=worker):
                out = self.step(data)
            self.graphs[key] = graph, data, out
        torch.cuda.current_stream().wait_stream(worker)

    @torch.inference_mode()
    def verify(self, blocks):
        key = self.key(blocks, len(self.banks), self.row_limit)
        if not self.fixed:
            return self.step(blocks)
        if key not in self.graphs:
            raise ValueError("Uncaptured verification shape")
        graph, data, out = self.graphs[key]
        for a, b in zip(data, blocks, strict=True):
            a.copy_from(b)
        graph.replay()
        return out
