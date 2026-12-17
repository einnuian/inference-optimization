"""Trainable MTP model using a frozen target's token space and prefix features."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .decode import Block, decode_head, reuse


@dataclass(frozen=True)
class Config:
    target: int = 4096
    vocab: int = 151936
    taps: tuple = (1, 17, 33)
    window: int = 32
    slots: int = 7
    width: int = 1024
    ffn: int = 3072
    heads: int = 16
    layers: int = 2
    rank: int = 128


def rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def linear(a, b):
    return nn.Linear(a, b, bias=False)


class Mixer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.query = linear(c.width, c.width)
        self.kv = linear(c.width, 2 * c.width)
        self.out = linear(c.width, c.width)
        self.gate_up = linear(c.width, 2 * c.ffn)
        self.down = linear(c.ffn, c.width)
        self.pre = nn.RMSNorm(c.width, eps=1e-6)
        self.mid = nn.RMSNorm(c.width, eps=1e-6)

    def heads(self, x):
        return x.reshape(x.size(0), x.size(1), self.c.heads, -1).transpose(1, 2)

    def forward(self, x, memory, mask):
        z = self.pre(x)
        q = self.heads(self.query(z))
        k, v = self.kv(torch.cat([memory, z], dim=1)).chunk(2, dim=-1)
        y = F.scaled_dot_product_attention(q, self.heads(k), self.heads(v), attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape_as(x))
        gate, up = self.gate_up(self.mid(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Compact(nn.Module):
    """All parameters start fresh. The caller supplies frozen embeddings and readout."""
    def __init__(self, c=Config()):
        super().__init__()
        if c.width % c.heads or min(c.window, c.slots, c.layers, c.rank) < 1:
            raise ValueError(c)
        self.c = c
        self.features = linear(len(c.taps)*c.target, c.width)
        self.embed = linear(c.target, c.width)
        self.positions = nn.Parameter(torch.randn(c.slots, c.width)*0.5)
        self.history = nn.Parameter(torch.randn(c.window, c.width)*0.12)
        self.mixers = nn.ModuleList(Mixer(c) for _ in range(c.layers))
        self.project = linear(c.width, c.target)
        self.final = nn.RMSNorm(c.target, eps=1e-6)
        self.bias_in = linear(c.target, c.rank)
        self.bias_out = linear(c.rank, c.vocab)
        nn.init.normal_(self.bias_out.weight, std=0.01)

    def memory(self, features):
        # Normalize each layer separately. A token's transform never mixes time steps.
        return self.features(torch.cat([rms(t) for t in features], -1))

    def mix(self, memory, anchors, embeddings):
        """Only rows strictly before an anchor and its own embedding are visible."""
        c = self.c
        offsets = torch.arange(-c.window, 0, device=memory.device)
        indexes = anchors[:, None] + offsets
        valid = indexes >= 0
        bank = memory[indexes.clamp_min(0)]
        bank = bank.masked_fill(~valid.unsqueeze(-1), 0)
        x = self.embed(rms(embeddings)) + bank[:, -1]
        x = x[:, None] + self.positions.to(x.dtype)
        ctx = rms(bank + self.history.to(bank.dtype))
        mask = F.pad(valid, (0, c.slots), value=True)[:, None, None, :]
        if hasattr(self, "slot_visibility"):
            mask = mask & self.slot_visibility
        for layer in self.mixers:
            x = layer(x, ctx, mask)
        return rms(x), bank, valid, indexes

    def forward(self, memory, anchors, embeddings):
        """The first slot for anchor a predicts the token at a+1."""
        x, _, _, _ = self.mix(memory, anchors, embeddings)
        return self.final(self.project(x))

    def correction(self, preceding):
        return self.bias_out(rms(self.bias_in(rms(preceding))))

    def correction_for(self, preceding, prediction):
        return self.correction(preceding)


class Transition:
    markov_head_type = "vanilla"

    def __init__(self, model, embed):
        self.model, self.embed = model, embed

    def compute_step_bias(self, previous, hidden):
        return self.model.correction(self.embed(previous))


class CompactDraft:
    def __init__(self, model, target, policy):
        self.model, self.policy = model, policy
        self.embed = target.get_input_embeddings()
        self.head = target.get_output_embeddings()
        self.markov_head = Transition(model, self.embed)
        if hasattr(model, "transition") and policy != "fresh" and not policy.startswith("graph-"):
            raise ValueError("A gated block requires fresh predictions at each start")

    def logits(self, prediction):
        """Project one block and bind its transitions to the current draft runner."""
        if hasattr(self.model, "transition"):
            self.markov_head = self.model.transition(self.embed, prediction)
        return self.head(prediction)

    def begin(self, tokens, output, positions, prefix_size):
        self.pending, self.raw, self.committed = None, None, 0
        self.collect(output, prefix_size)

    def collect(self, output, n):
        w = self.model.c.window
        # Preserve all accepted feature slices across a skipped draft. Copy the
        # short window so it cannot retain the full prompt's allocation.
        current = [output.hidden_states[i+1][0, max(0, n-w):n] for i in self.model.c.taps]
        self.append_raw(current, n)

    def append_raw(self, current, n):
        self.append_window(current, n, len(self.model.c.taps))

    def append_window(self, current, n, count):
        w = self.model.c.window
        if (len(current) != count or any(len(x) != min(n, w) for x in current)
                or self.raw is not None and len(self.raw) != count):
            raise ValueError("Missing compact draft context")
        if self.raw is None:
            self.raw = [v.clone() for v in current]
        else:
            self.raw = [torch.cat([a, b], dim=0)[-w:] for a, b in zip(self.raw, current)]
        self.committed += n

    def propose(self, tokens, start):
        if self.committed != start:
            raise ValueError("Missing history in the compact drafter")
        if self.pending is not None:
            block, self.pending = self.pending, None
            return block, True
        memory = self.model.memory(self.raw)
        anchor = tokens[:, start]
        hidden = self.model(memory, anchor.new_full((1,), len(memory)), self.embed(anchor))
        base = self.logits(hidden)
        return Block(decode_head(self, base, anchor), base), False

    def update(self, output, block, proposal, target_ids, n, committed):
        self.collect(output, n)
        self.pending = reuse(self, self.policy, block, n, committed[:, -1:], target_ids, proposal)
