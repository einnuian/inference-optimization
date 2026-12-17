"""Persistent future-state drafter. All coordinates are absolute, zero-based token positions."""
from __future__ import annotations
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ReserveConfig:
    width: int = 2048
    ffn: int = 12288
    target_width: int = 4096
    n_query: int = 32
    n_kv: int = 8
    head_dim: int = 128
    vocab: int = 151936
    rank: int = 512
    summary: int = 64
    shortlist: int = 32
    states: int = 16
    active: int = 7
    position_table: int = 16
    taps: int = 18
    window: int = 512
    refresh_layers: tuple = (1, 9, 17, 25, 33)
    recurrent_layer: int = 17
    mode: str = "recurrent"  # matched_fresh, stop_reserve_grad, always_refresh
    global_context: bool = False
    full_head: bool = False
    prefix_residual: str = "none"  # conditioned, anchor_control
    prefix_residual_width: int = 128

    def __post_init__(self):
        if not 1 <= self.active <= self.states <= self.position_table:
            raise ValueError("active <= states <= position_table is required")
        if self.n_query % self.n_kv or self.head_dim % 2 or self.summary > self.rank:
            raise ValueError("Incompatible attention or lexical-head dimensions")
        if self.mode not in {"recurrent", "matched_fresh", "stop_reserve_grad", "always_refresh"}:
            raise ValueError("Unknown control mode")
        if self.prefix_residual not in {"none", "conditioned", "anchor_control"}:
            raise ValueError("Unknown prefix residual mode")
        if self.prefix_residual_width < 1:
            raise ValueError("Prefix residual width must be positive")


@dataclass
class History:
    bank: Tensor
    positions: Tensor
    sampled_ids: Tensor
    rejected_start: int
    rejected_features: Tensor | None  # [later layers, rejected tokens, target width]


def linear(din, dout):
    return nn.Linear(din, dout, bias=False)


def apply_rotary(x, positions, rotary):
    cos, sin = rotary(x, positions.unsqueeze(0))
    left, right = x.chunk(2, dim=-1)
    return x * cos.unsqueeze(1) + torch.cat((-right, left), dim=-1) * sin.unsqueeze(1)


def align(history_rows, old_positions, positions):
    """Carry differentiable rows into the same absolute coordinate, zeroing new slots."""
    indices = positions - old_positions[0]
    valid = (indices >= 0) & (indices < len(old_positions))
    return history_rows.index_select(0, indices.clamp(0, len(old_positions) - 1)) * valid[:, None]


class JointBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.pre = nn.RMSNorm(c.width, eps=1e-6)
        self.mid = nn.RMSNorm(c.width, eps=1e-6)
        self.q_norm = nn.RMSNorm(c.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(c.head_dim, eps=1e-6)
        self.q = linear(c.width, c.n_query * c.head_dim)
        self.k = linear(c.width, c.n_kv * c.head_dim)
        self.v = linear(c.width, c.n_kv * c.head_dim)
        self.out = linear(c.n_query * c.head_dim, c.width)
        self.gate = linear(c.width, c.ffn)
        self.up = linear(c.width, c.ffn)
        self.down = linear(c.ffn, c.width)

    def heads(self, x, heads):
        return x.view(1, -1, heads, self.c.head_dim).transpose(1, 2)

    def forward(self, x, past, positions, past_positions, native, rotary):
        query_input = self.pre(x)
        memory = query_input if past is None else self.pre(past)
        q = self.heads(self.q(query_input), self.c.n_query)
        q = self.q_norm(q).to(q.dtype)
        k = self.heads(self.k(memory), self.c.n_kv)
        k = self.k_norm(k).to(k.dtype)
        v = self.heads(self.v(memory), self.c.n_kv)
        q = apply_rotary(q, positions, rotary)
        k = apply_rotary(k, past_positions, rotary)
        if native is not None:
            k = torch.cat((native[0], k), dim=2)
            v = torch.cat((native[1], v), dim=2)
        joint = F.scaled_dot_product_attention(q, k, v, enable_gqa=self.c.n_query != self.c.n_kv)
        x = x + self.out(joint.transpose(1, 2).reshape(len(x), -1))
        h = self.mid(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


def stable_shortlist(values, count):
    """Select by descending value with lower token IDs winning boundary ties."""
    threshold = values.topk(count, dim=-1).values[:, -1:]
    higher = values > threshold
    ties = values == threshold
    take = higher | (ties & (ties.cumsum(dim=-1) <= count - higher.sum(dim=-1, keepdim=True)))
    return take.nonzero(as_tuple=False)[:, 1].reshape(len(values), count)


class PrefixResidual(nn.Module):
    """Condition later lexical states on frozen target token embeddings.

    The zero output projection preserves a transferred head at initialization.
    Target embeddings arrive through a callback and stay outside the drafter.
    """

    def __init__(self, c):
        super().__init__()
        self.row = linear(c.rank, c.prefix_residual_width)
        self.token = linear(c.target_width, c.prefix_residual_width)
        self.recurrent = linear(c.prefix_residual_width, c.prefix_residual_width)
        self.output = linear(c.prefix_residual_width, c.rank)
        nn.init.zeros_(self.output.weight)

    @staticmethod
    def normalize(value):
        normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + 1e-6)
        return normalized.to(value.dtype)

    def forward(self, row, embedding, state):
        embedding = embedding.detach().to(device=row.device, dtype=row.dtype)
        if embedding.shape != (self.token.in_features,):
            raise ValueError("The prefix residual requires one target token embedding")
        state = (self.row(self.normalize(row)) + self.token(self.normalize(embedding))
                 + self.recurrent(state)).tanh()
        return state, self.output(state)


class PrefixHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.project = linear(c.width, c.rank)
        self.table = nn.Embedding(c.vocab, c.rank)
        nn.init.normal_(self.table.weight, std=0.02)
        self.recurrent = linear(c.summary, c.summary)
        self.previous = linear(c.summary, c.summary)
        self.full = linear(c.summary, c.rank) if c.full_head else None
        self.prefix_residual = PrefixResidual(c) if c.prefix_residual != "none" else None

    def propose(self, rows, anchor_id, mode, generator, eos, *, embed_tokens=None):
        return self._condition(rows, anchor_id, mode, generator, eos, None, embed_tokens)

    def forced_logits(self, rows, anchor_id, tokens, *, embed_tokens=None):
        if len(tokens) != len(rows) or not len(tokens):
            raise ValueError("Each draft row requires one reference token")
        return self._condition(rows, anchor_id, None, None, (), tokens, embed_tokens)[1]

    def _condition(self, rows, anchor_id, mode, generator, eos, tokens, embed_tokens=None):
        if self.prefix_residual is not None and embed_tokens is None:
            raise ValueError("A prefix residual requires the frozen target embedding callback")
        z = self.project(rows)
        if self.full is None:
            base = F.linear(z, self.table.weight)
            candidates = stable_shortlist(base.detach(), self.c.shortlist)
        h = rows.new_zeros(self.c.summary)
        prefix_state = (rows.new_zeros(self.c.prefix_residual_width)
                        if self.prefix_residual is not None and len(z) > 1 else None)
        previous_id = anchor_id
        ids, logits = [], []
        for j in range(len(z)):
            token = self.table.weight[previous_id, :self.c.summary]
            h = (self.recurrent(h) + self.previous(token)).tanh()
            if self.full:
                corrected = F.linear(z[j] + self.full(h), self.table.weight).float()
            else:
                selected = candidates[j]
                delta = self.table(selected)[:, -self.c.summary:] @ (h * z[j, :self.c.summary].tanh())
                corrected = base[j].float().scatter_add(0, selected, delta.float())
            if self.prefix_residual is not None and j > 0:
                predecessor = previous_id if self.c.prefix_residual == "conditioned" else anchor_id
                prefix_state, residual = self.prefix_residual(z[j], embed_tokens(predecessor), prefix_state)
                corrected = corrected + F.linear(residual, self.table.weight).float()
            logits.append(corrected)
            with torch.no_grad():
                previous_id = draw(corrected, mode, generator) if tokens is None else tokens[j]
            ids.append(previous_id)
            if previous_id in eos:
                break
        return torch.tensor(ids, device=rows.device), torch.stack(logits)


def draw(logits, mode, generator):
    if mode == "greedy":
        return int(logits.argmax())
    if mode != "stochastic":
        raise ValueError(f"Unknown decode mode: {mode}")
    return int(torch.multinomial(logits.float().softmax(-1), 1, generator=generator))


class ReserveB(nn.Module):
    def __init__(self, c=ReserveConfig()):
        super().__init__()
        self.c = c
        self.anchor_input = linear(c.target_width, c.width)
        self.clean_input = linear(c.target_width, c.width)
        self.rejected_input = linear(c.target_width, c.width)
        self.tap_weights = nn.Parameter(torch.zeros(c.taps))
        self.rejected_type = nn.Parameter(torch.zeros(c.width))
        self.offsets = nn.Parameter(torch.empty(c.position_table, c.width))
        nn.init.normal_(self.offsets, std=0.02)
        self.gate = nn.Linear(c.width, c.width)
        nn.init.constant_(self.gate.bias, -2)
        self.overlap = linear(c.width, c.width)
        self.refresh = nn.ModuleList(JointBlock(c) for _ in c.refresh_layers)
        self.recurrent = JointBlock(c)
        self.head = PrefixHead(c)

    def blend(self, features):
        weights = self.tap_weights.float().softmax(0).to(features.dtype)
        return torch.einsum("l,l...d->...d", weights, features)

    def forward(self, teacher, anchor_id, anchor_position, phase, history=None):
        c = self.c
        if not 0 <= phase < 4:
            raise ValueError("Phase must be in [0,3]")
        refresh = phase == 0 or c.mode == "always_refresh"
        n = c.active if phase == 3 or c.mode == "always_refresh" else c.states
        x0 = self.anchor_input(teacher.embed(anchor_id))
        if teacher.last_clean is not None:
            x0 = x0 + self.clean_input(self.blend(teacher.last_clean))
        x = x0 + self.offsets[:n].to(x0.dtype)
        positions = torch.arange(anchor_position + 1, anchor_position + 1 + n, device=x.device)
        if refresh:
            for j, (layer, block) in enumerate(zip(c.refresh_layers, self.refresh)):
                window = None if c.global_context or j + 1 == len(self.refresh) else c.window
                x = block(x, None, positions, positions, teacher.native(layer, window), teacher.rotary)
        else:
            if history is None:
                raise ValueError("A recurrent phase requires the preceding bank")
            old = history.bank
            if c.mode == "matched_fresh":
                old = self.offsets[:len(old)].to(old.dtype)
            elif c.mode == "stop_reserve_grad":
                old = torch.cat((old[:c.active], old[c.active:].detach()))
            x = x + self.gate(x0).sigmoid() * self.overlap(align(old, history.positions, positions))
            ids = self.anchor_input(teacher.embed(history.sampled_ids))
            memory = old + F.pad(ids, (0, 0, 0, len(old) - len(ids)))
            if history.rejected_features is not None:
                rejected = self.rejected_input(self.blend(history.rejected_features)) + self.rejected_type.to(old.dtype)
                start = history.rejected_start
                memory = memory + F.pad(rejected, (0, 0, start, len(old) - start - len(rejected)))
            native = teacher.native(c.recurrent_layer, None if c.global_context else c.window)
            x = self.recurrent(x, memory, positions, history.positions, native, teacher.rotary)
        return x, positions
