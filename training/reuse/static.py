"""Single-request controlled arithmetic with one shared Qwen for all methods.

Prefill stays in the pinned Transformers model. Decode addresses cached KV by
absolute token position. Masks hide all positions beyond each query's prefix.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch.nn import functional as F


class Cursor:
    def __init__(self):
        self.size = 0

    def get_seq_length(self):
        return self.size

    def crop(self, n):
        if not 0 <= n <= self.size:
            raise ValueError("Invalid verifier crop")
        self.size = n


def attention(query, key, value, visible):
    """Pack the grouped queries into the query axis, without expanding the KV bank."""
    b, h, n, dim = query.shape
    hk = key.size(1)
    if b != 1 or h % hk or key.shape != value.shape or visible.shape != (n, key.size(-2)):
        raise ValueError("Invalid grouped attention geometry")
    group = h//hk
    q = query.reshape(1, hk, group*n, dim)
    mask = visible.repeat(group, 1)[None, None]
    out = F.scaled_dot_product_attention(q, key, value, attn_mask=mask, dropout_p=0.)
    return out.reshape(b, h, n, dim).transpose(1, 2).contiguous()


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x*cos + torch.cat([-b, a], -1)*sin


def ancestry(slots, visible):
    """A parent precedes its children. Sorting visible slots restores path order."""
    ids = visible.index_select(1, slots)
    return torch.where(ids, slots[None], visible.size(1)).sort(-1).values


class StaticQwen:
    """Batch-one decoder for dense full-attention Qwen3. Calls must be serialized."""

    make_cache = Cursor

    def __init__(self, target, capacity=1536, fixed=True, *, ordered=False):
        c = target.config
        if (target.training or c.model_type != "qwen3" or c.attention_bias
                or c.hidden_act != "silu" or c.num_hidden_layers != len(target.model.layers)
                or any(kind != "full_attention" for kind in c.layer_types)
                or c.head_dim % 2 or c.num_attention_heads % c.num_key_value_heads):
            raise ValueError("Requires the pinned dense Qwen3 attention layout")
        self.original = target
        self.bank = {}
        self.graphs = {}
        self.width = c.head_dim
        self.capacity = capacity
        self.fixed = fixed
        self.ordered = ordered
        self.uniform_norm = False
        self.uniform_silu = False
        self.heads = c.num_attention_heads
        sample = target.get_input_embeddings().weight
        self.all_pos = torch.arange(capacity, dtype=torch.long, device=sample.device)
        self.pos = tuple(t[:, None] for t in target.model.rotary_emb(sample, self.all_pos[None]))
        for i in range(c.num_hidden_layers):
            shape = (1, c.num_key_value_heads, capacity, self.width)
            self.bank[i] = (sample.new_zeros(shape), sample.new_zeros(shape))
        if fixed:
            from .matmul import linear
            self.linear = linear
        else:
            self.linear = lambda state, layer: layer(state)

    def get_input_embeddings(self):
        return self.original.get_input_embeddings()

    def get_output_embeddings(self):
        return self.original.get_output_embeddings()

    def _prefill(self, input_ids, position_ids, cache, output_hidden_states):
        from transformers import DynamicCache
        if input_ids.size(1) > self.capacity:
            raise ValueError("Prompt too long for static bank")
        dynamic = DynamicCache()
        out = self.original(input_ids=input_ids, position_ids=position_ids,
                            past_key_values=dynamic, output_hidden_states=output_hidden_states,
                            use_cache=True, logits_to_keep=1)
        n = input_ids.size(1)
        if dynamic.get_seq_length() != n or len(dynamic.layers) != len(self.bank):
            raise ValueError("Invalid Qwen prefill")
        for i, layer in enumerate(dynamic.layers):
            key, value = self.bank[i]
            key[:, :, :n].copy_(layer.keys)
            value[:, :, :n].copy_(layer.values)
        cache.size = n
        return SimpleNamespace(logits=out.logits, hidden_states=out.hidden_states)

    def project_attention(self, norm, attn):
        # The original schedule launches the value projection after Q/K normalization.
        return self.linear(norm, attn.q_proj), self.linear(norm, attn.k_proj), None

    def gate_up(self, z, mlp):
        return self.linear(z, mlp.gate_proj), self.linear(z, mlp.up_proj)

    def attention_input(self, i, a, norm, cos, sin, slots, rms, observe):
        n = norm.size(1)
        q0, k0, v0 = self.project_attention(norm, a)
        qp, kp = (x.view(1, n, -1, self.width) for x in (q0, k0))
        qn, kn = rms(qp, a.q_norm), rms(kp, a.k_norm)
        q = qn.transpose(1, 2)
        k = kn.transpose(1, 2)
        if v0 is None:
            v0 = self.linear(norm, a.v_proj)
        v = v0.view(1, n, -1, self.width).transpose(1, 2)
        key, value = self.bank[i]
        k = rotate(k, cos, sin)
        key.index_copy_(2, slots, k)
        value.index_copy_(2, slots, v)
        q = rotate(q, cos, sin)
        if observe is not None:
            observe(i, norm=norm, query=qp, key=kp, query_norm=qn, key_norm=kn,
                    value=v.transpose(1, 2), query_rope=q.transpose(1, 2), key_rope=k.transpose(1, 2))
        return q

    def step(self, ids, positions, *, layout=None, observe=None, shared=False):
        target = self.original.model
        linear = self.linear
        if self.uniform_norm:
            from .pointwise import rms
        else:
            def rms(x, module):
                return module(x)
        if self.uniform_silu:
            from .pointwise import activated
        x = target.embed_tokens(ids)
        n = ids.size(1)
        states = [x]
        cos, sin = (x.index_select(2, positions) for x in self.pos)
        if layout is None:
            slots = positions
            visible = self.all_pos[None] <= positions[:, None]
        else:
            slots, visible = layout
        if self.ordered:
            from .ordered import chronological
            path = None if layout is None else ancestry(slots, visible)
        for i, layer in enumerate(target.layers):
            a, m = layer.self_attn, layer.mlp
            norm = rms(x, layer.input_layernorm)
            q = self.attention_input(i, a, norm, cos, sin, slots, rms, observe)
            key, value = self.bank[i]
            if self.ordered:
                y = chronological(q, key, value, positions, path, shared=shared)
            else:
                y = attention(q, key, value, visible)
            hidden = y.view(1, n, -1)
            x = x + linear(hidden, a.o_proj)
            z = rms(x, layer.post_attention_layernorm)
            gate, up = self.gate_up(z, m)
            y = activated(gate, up) if self.uniform_silu else m.act_fn(gate) * up
            if observe is not None:
                observe(i, attention=hidden, residual=x, post_norm=z, gate=gate, up=up, product=y)
            x = x + linear(y, m.down_proj)
            if observe is not None:
                observe(i, result=x)
            states.append(x)
        states[-1] = rms(x, target.norm)
        return SimpleNamespace(logits=linear(states[-1], self.get_output_embeddings()),
                               hidden_states=tuple(states))

    @torch.inference_mode()
    def capture(self, widths):
        """Warm up every decode shape before recording. Output buffers expire at the next call."""
        if not self.all_pos.is_cuda:
            raise RuntimeError("CUDA graphs require a GPU")
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            for n in sorted(set(widths)):
                if not self.supports_width(n) or n in self.graphs:
                    raise ValueError("Invalid capture width")
                ids = self.all_pos.new_zeros((1, n))
                pos = self.all_pos[:n].clone()
                for _ in range(2):
                    self.step(ids, pos)
                worker.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=worker):
                    output = self.step(ids, pos)
                self.graphs[n] = (graph, ids, pos, output)
        torch.cuda.current_stream().wait_stream(worker)

    def supports_width(self, n):
        return 1 <= n <= 16 or (self.ordered and n in (24, 32))

    def __call__(self, input_ids, position_ids, past_key_values, use_cache,
                 output_hidden_states, logits_to_keep=None):
        cache = past_key_values
        if input_ids.shape != position_ids.shape or input_ids.size(0) != 1 or not use_cache:
            raise ValueError("Single cached request required")
        if not cache.size:
            if logits_to_keep != 1:
                raise ValueError("Prefill must request one output row")
            return self._prefill(input_ids, position_ids, cache, output_hidden_states)
        n = input_ids.size(1)
        if not self.supports_width(n) or n+cache.size > self.capacity:
            raise ValueError("Static bank capacity exceeded")
        # The absolute positions always come from the committed cursor, exactly
        # as they do in generate(). Cropping is logical, and the next call
        # overwrites any stale speculative entries at the same positions.
        positions = self.all_pos[cache.size:cache.size+n]
        if self.graphs:
            graph, ids, pos, output = self.graphs[n]
            ids.copy_(input_ids)
            pos.copy_(positions)
            graph.replay()
        else:
            output = self.step(input_ids, positions)
        cache.size += n
        return output
