"""Two-stage Qwen3-8B EAGLE-4 training on one unpadded conversation at a time.

The implementation follows NVIDIA NeMo Automodel revision 0d6313b855dfcd09093542fde1dc6c3f199bea1a,
examples/speculative/eagle4/qwen3_8b_eagle4*.yaml and components/speculative/eagle.
The frozen Qwen supplies the token lookup on its own device. Only draft weights
and, in stage two, the two candidate projections enter the checkpoint.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _bounded(fn, *args):
    # Recompute only a tile's activations on backward. A full seven-depth
    # probability tensor at 4096 x 151936 would itself occupy about 16 GiB.
    if torch.is_grad_enabled() and any(t.requires_grad for t in args):
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def _rotate(x, positions, inv_freq):
    angle = torch.outer(positions.float(), inv_freq.float())
    a, b = x.chunk(2, dim=-1)
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def _local_attention(q, keys, values, window, tile=256):
    """Attend to cached prefix keys and the same branch at every later depth."""
    depth = len(keys) - 1
    if depth >= window or len(keys) != len(values):
        raise ValueError("The draft depth must fit inside the attention window")
    width = window - depth
    outputs = []
    # q is [heads, sequence, head_dim]. Later depths have one fewer query.
    def attend(query, k, v, allowed, *branches):
        scores = (query @ k.transpose(-1, -2)).masked_fill(~allowed, -torch.inf)
        columns = [(query * later).sum(-1, keepdim=True) for later in branches[::2]]
        weights = torch.cat([scores, *columns], -1).float().mul_(query.shape[-1] ** -0.5)
        weights = weights.softmax(-1).to(query.dtype)
        out = weights[..., :k.size(1)] @ v
        for i, val in enumerate(branches[1::2]):
            out = out + weights[..., k.size(1) + i, None] * val
        return out

    for start in range(0, q.size(1), tile):
        stop = min(start + tile, q.size(1))
        left = max(0, start - width + 1)
        distance = (torch.arange(start, stop, device=q.device)[:, None]
                    - torch.arange(left, stop, device=q.device)[None, :])
        allowed = (distance >= 0) & (distance < width)
        branches = [t[:, start:stop] for pair in zip(keys[1:], values[1:]) for t in pair]
        outputs.append(_bounded(attend, q[:, start:stop], keys[0][:, left:stop],
                                values[0][:, left:stop], allowed, *branches))
    return torch.cat(outputs, 1)


class Eagle4(nn.Module):
    """A single recurrent Llama draft layer with EAGLE-3.1 feature and output norms."""

    def __init__(self, config, *, candidate=False, rank=128, window=2048, steps=7,
                 device=None, dtype=torch.float32):
        super().__init__()
        h, v = config.hidden_size, config.vocab_size
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.dim = getattr(config, "head_dim", None) or h // self.heads
        self.window, self.steps = window, steps
        if self.heads % self.kv_heads or self.dim % 2 or not 1 <= steps <= window:
            raise ValueError("Invalid EAGLE-4 head dimensions or window")
        self.taps = (2, config.num_hidden_layers // 2, config.num_hidden_layers - 3)
        if len(set(self.taps)) < 3 or min(self.taps) < 1:
            raise ValueError("Expected three distinct Qwen feature layers")
        rope = getattr(config, "rope_parameters", None) or {}
        theta = rope.get("rope_theta", getattr(config, "rope_theta", 1_000_000.0))
        freq = torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
        self.register_buffer("inv_freq", theta ** (-freq / self.dim), persistent=False)

        def linear(a, b):
            m = nn.Linear(a, b, bias=False, device=device, dtype=dtype)
            nn.init.normal_(m.weight, std=getattr(config, "initializer_range", 0.02))
            return m

        def norm():
            return nn.RMSNorm(h, eps=config.rms_norm_eps, device=device, dtype=dtype)

        self.fc_norm = nn.ModuleList(norm() for _ in self.taps)
        self.fc = linear(3 * h, h)
        self.input_layernorm, self.hidden_norm = norm(), norm()
        self.q_proj = linear(2 * h, self.heads * self.dim)
        self.k_proj = linear(2 * h, self.kv_heads * self.dim)
        self.v_proj = linear(2 * h, self.kv_heads * self.dim)
        self.o_proj = linear(self.heads * self.dim, h)
        self.post_attention_layernorm = norm()
        self.gate_proj = linear(h, config.intermediate_size)
        self.up_proj = linear(h, config.intermediate_size)
        self.down_proj = linear(config.intermediate_size, h)
        self.norm = norm()
        self.lm_head = linear(h, v)
        self.candidate = candidate
        self.num_candidates = min(128, v)
        if candidate:
            if not 0 < rank <= min(h, v):
                raise ValueError("Invalid candidate head rank")
            self.requires_grad_(False)
            self.efficient_lm_head_down_proj = linear(h, rank)
            self.efficient_lm_head = linear(rank, v)
            self.register_buffer("head_ready", torch.tensor(False, device=device))

    @torch.no_grad()
    def load_stage1(self, state_dict):
        """Load the frozen stage-one model and initialize balanced truncated SVD factors."""
        if not self.candidate:
            raise ValueError("Only the candidate stage accepts a stage-one checkpoint")
        head_keys = {"head_ready", "efficient_lm_head_down_proj.weight", "efficient_lm_head.weight"}
        if set(state_dict) != set(self.state_dict()) - head_keys:
            raise ValueError("Expected the complete stage-one EAGLE-4 state dict")
        self.head_ready.fill_(False)
        self.load_state_dict(state_dict, strict=False)
        weight = self.lm_head.weight
        rank = self.efficient_lm_head_down_proj.out_features
        # W.T @ W has dimension hidden_size. Split sqrt(singular_value)
        # between the two factors without allocating a vocabulary-sized U.
        gram = weight.new_zeros((weight.size(1), weight.size(1)), dtype=torch.float64)
        for part in weight.split(4096):
            rows = part.double()
            gram.addmm_(rows.T, rows)
        eigen, basis = torch.linalg.eigh(gram)
        eigen = eigen[-rank:].flip(0)
        basis = basis[:, -rank:].flip(1)
        scale = torch.where(eigen > eigen[0] * 1e-12, eigen.clamp_min(0).sqrt().sqrt(), 0.0)
        self.efficient_lm_head_down_proj.weight.copy_((basis * scale).T)
        proj = basis * torch.where(scale > 0, scale.reciprocal(), 0.0)
        up = self.efficient_lm_head.weight
        for first in range(0, len(weight), 4096):
            up[first:first + 4096].copy_(weight[first:first + 4096].double() @ proj)
        self.head_ready.fill_(True)

    def _step(self, hidden, embed, keys, values):
        fused = torch.cat((self.input_layernorm(embed), self.hidden_norm(hidden)), -1)
        positions = torch.arange(len(hidden), device=hidden.device) + len(keys)

        def project(layer):
            return layer(fused).view(len(hidden), -1, self.dim).transpose(0, 1)

        q = _rotate(project(self.q_proj), positions, self.inv_freq)
        k = _rotate(project(self.k_proj), positions, self.inv_freq)
        repeats = self.heads // self.kv_heads
        keys.append(k.repeat_interleave(repeats, 0))
        values.append(project(self.v_proj).repeat_interleave(repeats, 0))
        attended = _local_attention(q, keys, values, self.window)
        x = hidden + self.o_proj(attended.transpose(0, 1).reshape(len(hidden), -1))
        z = self.post_attention_layernorm(x)
        return self.norm(x + self.down_proj(F.silu(self.gate_proj(z)) * self.up_proj(z)))

    def _candidate_loss(self, hidden, down, up):
        # Stage two distils the draft's distribution, including its mistakes.
        with torch.no_grad():
            target = self.lm_head(hidden).float().log_softmax(-1)
        output = F.linear(F.linear(hidden, down), up).float().log_softmax(-1)
        return F.kl_div(output, target, log_target=True, reduction="sum")

    @staticmethod
    def _draft_loss(hidden, head, target):
        logits = F.linear(hidden, head)
        return F.cross_entropy(logits.float(), target.float().softmax(-1), reduction="sum")

    def _loss(self, hidden, positions, logits):
        result = hidden.new_zeros((), dtype=torch.float32)
        # Sorted supervised rows are a suffix of the same teacher projection at every depth.
        # Views here avoid a separate sequence-by-vocabulary copy for each unroll.
        for start in range(0, len(positions), 512):
            index = positions[start:start + 512]
            selected = hidden.index_select(0, index)
            if self.candidate:
                loss = _bounded(self._candidate_loss, selected, self.efficient_lm_head_down_proj.weight,
                                self.efficient_lm_head.weight)
            else:
                target = logits[-len(positions):][start:start + 512]
                loss = _bounded(self._draft_loss, selected, self.lm_head.weight, target)
            result = result + loss
        return result / len(positions)

    def forward(self, teacher, ids, mask, progress):
        """Use token-aligned assistant labels and Qwen logits for the next token."""
        del progress
        if ids.ndim != 2 or ids.size(0) != 1 or mask.shape != ids.shape or not 3 <= ids.size(1) <= 4096:
            raise ValueError("Expected one unpadded conversation of length 3..4096")
        if ids.device != mask.device or ids.dtype != torch.long or mask.dtype != torch.long:
            raise ValueError("Expected token IDs and an aligned long mask on the teacher device")
        if self.candidate and not self.head_ready.item():
            raise RuntimeError("Initialize the candidate head with load_stage1 before training")
        dest, dtype = self.fc.weight.device, self.fc.weight.dtype
        supervised = torch.nonzero(mask[0, 2:], as_tuple=True)[0]
        if not len(supervised):
            raise ValueError("No assistant token follows the first two tokens")
        with torch.no_grad():
            result = teacher.model(input_ids=ids[:, :-1], output_hidden_states=True, use_cache=False)
            features = [result.hidden_states[t][0, :-1].to(dest, dtype) for t in self.taps]
            embeddings = teacher.get_input_embeddings()(ids[0, 1:-1]).to(dest, dtype)
            logits = None
            if not self.candidate:
                target = result.last_hidden_state[0].index_select(0, supervised + 1)
                logits = teacher.lm_head(target).to(dest, dtype)
            supervised = supervised.to(dest)
            del result

        x = self.fc(torch.cat([norm(h) for norm, h in zip(self.fc_norm, features)], -1))
        keys, values = [], []
        loss = x.new_zeros((), dtype=torch.float32)
        for d in range(min(self.steps, len(embeddings))):
            selected = supervised[supervised >= d] - d
            if not len(selected):
                break
            x = self._step(x[:len(embeddings) - d], embeddings[d:], keys, values)
            loss = loss + (0.8 ** d) * self._loss(x, selected, logits)
        return loss / sum(0.8 ** d for d in range(self.steps))

    objective = forward


def build(method, teacher, snapshot, root, device):
    """Build a new draft or an uninitialized head for a trained first-stage draft."""
    del snapshot, root
    if method not in ("eagle4", "eagle4_head"):
        raise ValueError(f"Unknown method {method}")
    teacher.eval().requires_grad_(False)
    return Eagle4(teacher.config, candidate=(method == "eagle4_head"), device=device,
                  dtype=teacher.lm_head.weight.dtype)
