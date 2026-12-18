"""Train the common Qwen3-8B DSpine and Compact starting point in PyTorch.

The architecture follows tencent/Qwen3-8B-DSpine-b16 at 3b1e69d0354f9281fd6d9e3ca0cbf39c8185db63.
The equations follow sgl-project/SpecForge at 1b5c0dde137a28447606ffb6078e01eddfa77980.
See its qwen3-8b-dspine preset, algorithms/objectives/{inputs,protocols/dspine}.py,
modeling/draft/heads/{transfer_space,adjacent_injection}.py and the dense reference
in tests/test_modeling/test_dspine_optimizations.py. Each call scores one sequence.
The outer loop owns the optimizer and the number of sequences in each update.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Preset:
    width: int = 4096
    vocab: int = 151936
    ffn: int = 12288
    heads: int = 32
    kv_heads: int = 8
    taps: tuple = (1, 9, 17, 25, 33)
    layers: int = 5
    rank: int = 1024
    message: int = 512
    mask_id: int = 151669
    slots: int = 16
    anchors: int = 512
    top_k: int = 16


def blocks(mask, cfg, starts=None, *, allow_boundary=False):
    """Choose adjacent assistant tokens and end each rollout at its first gap."""
    valid = mask.bool()
    allowed_starts = valid[:-1] & valid[1:]
    if allow_boundary:
        if starts is None:
            raise ValueError("Supply explicit anchors for Compact's sampling rule")
        # The anchor is context. Only subsequent tokens contribute to the loss.
        allowed_starts = valid[1:]
    if starts is None:
        starts = allowed_starts.nonzero().flatten()
        if starts.numel() > cfg.anchors:
            order = torch.randperm(starts.numel(), device=mask.device)
            starts = starts[order[:cfg.anchors]].sort().values
    elif (starts.ndim != 1 or starts.dtype != torch.long or starts.device != mask.device
          or starts.numel() > cfg.anchors or starts.unique().numel() != starts.numel()
          or not ((starts >= 0) & (starts < len(allowed_starts))).all()
          or not allowed_starts[starts].all()):
        raise ValueError("Invalid explicit DSpine anchors")
    if not starts.numel():
        raise ValueError("DSpine requires two consecutive supervised tokens")
    slots = torch.arange(cfg.slots, device=mask.device)
    positions = starts[:, None] + slots
    locations = positions.clamp_max(mask.numel() - 1)
    allowed = (positions < mask.numel()) & valid[locations]
    if allow_boundary:
        allowed[:, 0] = True
    keep = allowed.long().cumprod(1).bool() & (slots > 0)
    return positions, keep


def replacement_probability(progress):
    if not 0 <= progress <= 1:
        raise ValueError("Training progress must be in [0, 1]")
    return 0.5 * min(1., max(0., 2. - 6. * progress))


@torch.no_grad()
def transfer_space(head, rank):
    """Whiten the frozen output vectors and seed the learned readouts with their principal axes."""
    vocab, width = head.shape
    moment = torch.zeros(width, width, device=head.device, dtype=torch.float32)
    total = moment.new_zeros(width)
    for rows in head.split(4096):
        unit = F.normalize(rows.float(), dim=-1)
        total.add_(unit.sum(0))
        moment.addmm_(unit.T, unit)
    mean = total / vocab
    moment.sub_(vocab * torch.outer(mean, mean))
    values, axes = torch.linalg.eigh(moment)
    values, axes = values[-rank:], axes[:, -rank:].contiguous()
    if not (torch.isfinite(values) & (values > 0)).all():
        raise ValueError("The target head lacks enough positive principal directions")
    codes = head.new_empty(vocab, rank)
    for rows, out in zip(head.split(4096), codes.split(4096)):
        projected = (F.normalize(rows.float(), dim=-1) - mean) @ axes
        out.copy_(F.normalize(projected / values.sqrt(), dim=-1))
    return codes, axes.T


class RMS(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        y = x.float()
        return self.weight * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def rotate(x, positions):
    """Apply Qwen's split-half rotary embedding before grouped query attention."""
    width = x.size(-1)
    axis = torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
    angles = positions[:, None].float() * (1_000_000. ** (-axis / width))
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)


def visibility(starts, context, slots):
    """Expose target keys before the anchor and the causal prefix of each draft block."""
    device = starts.device
    idx = torch.arange(starts.numel() * slots, device=device)
    block = idx // slots
    prefix = torch.arange(context, device=device) < starts[block, None]
    local = (block[:, None] == block) & (idx[:, None] >= idx)
    return torch.cat((prefix, local), -1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dim = cfg.width // cfg.heads
        self.q_proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.k_proj = nn.Linear(cfg.width, dim * cfg.kv_heads, bias=False)
        self.v_proj = nn.Linear(cfg.width, dim * cfg.kv_heads, bias=False)
        self.o_proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.q_norm, self.k_norm = RMS(dim), RMS(dim)

    def forward(self, x, memory, positions):
        cfg = self.cfg
        context = memory.size(0)
        common = torch.cat((memory, x.flatten(0, 1)))
        pos = positions.flatten()
        full = torch.cat((torch.arange(context, device=x.device), pos))
        q = self.q_norm(self.q_proj(x).reshape(-1, cfg.heads, cfg.width // cfg.heads))
        k = self.k_norm(self.k_proj(common).view(len(common), cfg.kv_heads, -1))
        v = self.v_proj(common).view_as(k)
        q = rotate(q, pos).transpose(0, 1)[None]
        k = rotate(k, full)
        # Grouping limits temporary attention scores when fused SDPA is unavailable.
        outputs = []
        for start in range(0, len(positions), 32):
            group = positions[start:start + 32, 0]
            begin, end = start * cfg.slots, (start + len(group)) * cfg.slots
            mask = visibility(group, context, cfg.slots)

            def keys(t):
                local = torch.cat((t[:context], t[context + begin:context + end]))
                expanded = local.repeat_interleave(cfg.heads // cfg.kv_heads, dim=1)
                return expanded.transpose(0, 1)[None]

            out = F.scaled_dot_product_attention(q[:, :, begin:end], keys(k), keys(v), attn_mask=mask)
            outputs.append(out.squeeze(0).transpose(0, 1))
        return self.o_proj(torch.cat(outputs).reshape_as(x))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.width, cfg.ffn, bias=False)
        self.up_proj = nn.Linear(cfg.width, cfg.ffn, bias=False)
        self.down_proj = nn.Linear(cfg.ffn, cfg.width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMS(cfg.width)
        self.post_attention_layernorm = RMS(cfg.width)
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, memory, positions):
        x = x + self.self_attn(self.input_layernorm(x), memory, positions)
        return x + self.mlp(self.post_attention_layernorm(x))


class Injection(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.readouts = nn.ModuleList(nn.Linear(cfg.width, cfg.rank, bias=False)
                                      for _ in range(cfg.layers))
        self.writes = nn.ModuleList(nn.Linear(cfg.message, cfg.width, bias=False)
                                    for _ in range(cfg.layers))
        self.receiver_gate = nn.Linear(cfg.rank, cfg.message, bias=False)
        self.bias = nn.Parameter(torch.zeros(cfg.message))
        self.predecessor_gate = nn.Linear(cfg.rank, cfg.message, bias=False)
        self.message = nn.Linear(cfg.rank, cfg.message, bias=False)
        nn.init.zeros_(self.predecessor_gate.weight)
        for write in self.writes:
            nn.init.zeros_(write.weight)
        self.scale = math.sqrt(cfg.rank)

    def feature(self, x, index):
        z = self.readouts[index](x)
        return (self.scale * F.normalize(z.float(), dim=-1)).to(x.dtype)

    def write(self, x, receiver, sender, index):
        gate = torch.sigmoid(self.receiver_gate(receiver) + self.predecessor_gate(sender) + self.bias)
        delta = self.writes[index](gate * self.message(sender))
        rms = torch.linalg.vector_norm(x.float(), dim=-1, keepdim=True) / math.sqrt(x.size(-1))
        return x + rms.to(x.dtype) * delta

    def forward(self, x, codes, index, replace):
        receiver = self.feature(x, index)
        sender = torch.cat((codes[:, :1] * self.scale, receiver[:, 1:-1]), 1)
        if index < 3:
            sender = torch.where(replace[:, None, None], codes[:, :-1] * self.scale, sender)
        updated = self.write(x[:, 1:], receiver[:, 1:], sender, index)
        return torch.cat((x[:, :1], updated), 1)


@torch.no_grad()
def capture(teacher, ids, taps, device):
    """Capture decoder outputs in tap order and the normalized final Qwen states."""
    saved, hooks = {}, []
    try:
        for i in taps:
            def receive(module, args, output, idx=i):
                saved[idx] = output[0] if isinstance(output, tuple) else output

            hooks.append(teacher.model.layers[i].register_forward_hook(receive))
        result = teacher.model(input_ids=ids, use_cache=False, output_hidden_states=False)
        features = torch.cat([saved[i][0] for i in taps], -1)
        return features.to(device), result.last_hidden_state[0].to(device)
    finally:
        for hook in hooks:
            hook.remove()


def loss_statistics(logits, target, labels, weights, refined_scores, candidates):
    """Return additive weighted sums so candidate masks work across projection chunks."""
    ce = F.cross_entropy(logits, labels, reduction="none")
    teacher = target.softmax(-1)
    l1 = (logits.softmax(-1) - teacher).abs().sum(-1)
    match = candidates == labels[:, None]
    ce_weights = weights * match.any(-1)
    l1_weights = weights * (teacher.gather(1, candidates).sum(-1) > 1e-4)
    refined_ce = F.cross_entropy(refined_scores, match.long().argmax(-1), reduction="none")
    distribution = target.gather(1, candidates).softmax(-1)
    refined_l1 = (refined_scores.softmax(-1) - distribution).abs().sum(-1)
    return torch.stack(((weights * ce).sum(), (weights * l1).sum(),
                        (ce_weights * refined_ce).sum(), ce_weights.sum(),
                        (l1_weights * refined_l1).sum(), l1_weights.sum()))


def objective_loss(stats, weights, alignment, progress):
    ce, l1, ref_ce, covered, ref_l1, eligible = stats
    # The alignment coefficient is the detached weighted CE for this sequence.
    scale = ce.detach() / weights.sum()
    ramp = min(1., progress / 0.04)
    refine = 0.1 * ref_ce / covered.clamp_min(1e-30) + 0.9 * ref_l1 / eligible.clamp_min(1e-30)
    return 0.1 * ce + 0.9 * l1 + 0.5 * ramp * scale * alignment + refine * weights.numel()


class DSpine(nn.Module):
    def __init__(self, teacher, device, cfg=Preset(), chunk=256, *, share_frozen=False):
        super().__init__()
        self.cfg, self.chunk = cfg, chunk
        emb = teacher.get_input_embeddings().weight.detach()
        head = teacher.get_output_embeddings().weight.detach()
        if emb.shape != (cfg.vocab, cfg.width) or head.shape != emb.shape or emb.dtype != head.dtype:
            raise ValueError("Expected matching Qwen vocabulary and embedding dimensions")
        self.register_buffer("embeddings", emb.to(device, copy=not share_frozen), persistent=False)
        self.register_buffer("head", head.to(device, copy=not share_frozen), persistent=False)
        with torch.device(device):
            self.fc = nn.Linear(len(cfg.taps) * cfg.width, cfg.width, bias=False)
            self.hidden_norm = RMS(cfg.width)
            self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
            self.norm = RMS(cfg.width)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
            self.injection = Injection(cfg)
        self.to(dtype=head.dtype)
        codes, axes = transfer_space(self.head, cfg.rank)
        self.register_buffer("transfer_codes", codes)
        for projection in self.injection.readouts:
            with torch.no_grad():
                projection.weight.copy_(axes)

    def layer(self, index, hidden, memory, positions, codes, replace):
        raw = self.layers[index](hidden, memory, positions)
        updated = self.injection(raw, codes, index, replace)
        features = self.injection.feature(updated, index)
        alignment = 1 - F.cosine_similarity(features.float(), codes.float(), dim=-1)
        return updated, raw, alignment

    def project(self, hidden, raw, target, sender, labels, weights):
        logits = F.linear(hidden, self.head).float()
        teacher = F.linear(target, self.head).float()
        ids = logits.detach().topk(self.cfg.top_k).indices
        receiver = self.injection.feature(raw, -1)
        refined = self.norm(self.injection.write(raw, receiver, sender * self.injection.scale, -1))
        scores = torch.einsum("nh,nkh->nk", refined, self.head[ids]).float()
        return loss_statistics(logits, teacher, labels, weights, scores, ids)

    def forward(self, teacher, ids, mask, progress, *, starts=None, allow_boundary=False):
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape != mask.shape:
            raise ValueError("Expected a single unpacked sequence and an aligned assistant mask")
        if ids.dtype != torch.long or mask.dtype != torch.long or mask.device != ids.device:
            raise ValueError("The token IDs and assistant mask must be long tensors on the same device")
        probability = replacement_probability(progress) if self.training else 0.
        cfg, device = self.cfg, self.head.device
        positions, keep = blocks(mask[0].to(device), cfg, starts, allow_boundary=allow_boundary)
        labels = ids[0].to(device)[positions.clamp_max(ids.size(1) - 1)]
        noisy = torch.full_like(labels, cfg.mask_id)
        noisy[:, 0] = labels[:, 0]
        features, final = capture(teacher, ids, cfg.taps, device)
        memory = self.hidden_norm(self.fc(features))
        hidden = F.embedding(noisy, self.embeddings)
        codes = F.embedding(labels, self.transfer_codes)
        replace = (torch.rand(len(labels), device=device) < probability if probability
                   else torch.zeros(len(labels), dtype=torch.bool, device=device))
        alignment = torch.zeros_like(labels, dtype=torch.float32)
        for i in range(cfg.layers):
            hidden, raw, error = checkpoint(self.layer, i, hidden, memory, positions, codes, replace,
                                            use_reentrant=False, preserve_rng_state=False)
            alignment = alignment + error / cfg.layers

        # Project only valid predictions. Qwen's state at token t-1 predicts token t.
        rows, slots = keep.nonzero(as_tuple=True)
        weights = torch.exp(-(slots.float() - 1.) / 7.)
        alignment_sum = (alignment[rows, slots] * weights).sum()
        inputs = (self.norm(hidden[rows, slots]), raw[rows, slots],
                  final[positions[rows, slots] - 1], codes[rows, slots - 1], labels[rows, slots], weights)
        sums = [checkpoint(self.project, *chunk, use_reentrant=False, preserve_rng_state=False)
                for chunk in zip(*(t.split(self.chunk) for t in inputs))]
        return objective_loss(torch.stack(sums).sum(0), weights, alignment_sum, progress)

    objective = forward


def build(method, teacher, snapshot, root, device):
    """Both names identify one fresh baseline before any Compact-specific changes."""
    if method not in {"compact", "dspine"}:
        raise ValueError("Expected compact or dspine")
    teacher.eval().requires_grad_(False)
    return DSpine(teacher, device)
