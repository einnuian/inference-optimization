"""RedHatAI P-EAGLE on the same Transformers verifier as the other drafters.

The evaluation adapter implements the one-rollout case of the Speculators
P-EAGLE training mask. A real row pairs H[t] with token[t+1]. The six future
rows carry the learned hidden mask and mask token. Real rows are causal, so
only the KV of real rows can be reused between calls. Index 0 in the target
hidden-state tuple denotes the embedding, as in vLLM's EAGLE-3 feature taps.
"""
from __future__ import annotations

import torch
from torch import nn

from ..acquire_released import validate_config
from .artifacts import read
from .decode import Block

TAPS = (2, 18, 33)
MASK = 151669
WIDTH = 7


def load_peagle(path, device="cuda"):
    """Read only the verified tensor archive and JSON configuration."""
    from safetensors.torch import load_file
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import (
        LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding,
    )
    cfg = read(path/"config.json")
    validate_config("peagle", cfg)
    t = cfg["transformer_layer_config"]
    if (cfg["norm_before_residual"] or cfg["norm_before_fc"] or cfg["mask_token_id"] != MASK
            or t["model_type"] != "llama" or t["layer_types"] != ["full_attention"]*4
            or t["attention_bias"] or t["mlp_bias"] or t["rope_parameters"]["rope_type"] != "default"):
        raise ValueError("Unsupported P-EAGLE checkpoint")
    c = LlamaConfig.from_dict(t)
    c._attn_implementation = "sdpa"
    d = c.hidden_size
    with torch.device("meta"):
        m = nn.Module()
        m.mask_hidden = nn.Parameter(torch.empty(1, 1, d*len(TAPS)))
        m.fc = nn.Linear(d*len(TAPS), d, bias=False)
        m.embed_tokens = nn.Embedding(c.vocab_size, d)
        m.layers = nn.ModuleList(LlamaDecoderLayer(c, i) for i in range(c.num_hidden_layers))
        m.layers[0].hidden_norm = LlamaRMSNorm(d, eps=c.rms_norm_eps)
        attn = m.layers[0].self_attn
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(attn, name, nn.Linear(d*2, getattr(attn, name).out_features, bias=False))
        m.norm = LlamaRMSNorm(d, eps=c.rms_norm_eps)
        m.lm_head = nn.Linear(d, c.vocab_size, bias=False)
    state = load_file(path/"model.safetensors", device="cpu")
    if len(state) != 42 or any(w.dtype != torch.bfloat16 for w in state.values()):
        raise ValueError("Unexpected P-EAGLE tensor archive")
    m.load_state_dict(state, strict=True, assign=True)
    m.rotary = LlamaRotaryEmbedding(c)
    return m.eval().requires_grad_(False).to(device)


def pack(tokens, features, mask_hidden, cur, start, positions, width=WIDTH):
    """No generated token after the anchor is read, including stale rejected entries."""
    if start <= cur or features.size(1) != start-cur or not 1 <= width <= 15:
        raise ValueError("Missing accepted P-EAGLE features")
    real = tokens[:, cur+1:start+1]
    ids = torch.cat((real, real.new_full((1, width-1), MASK)), dim=1)
    hidden = torch.cat((features, mask_hidden.expand(1, width-1, -1)), dim=1)
    stop = start + width-1
    pos = positions[:, cur:stop]
    if pos.size(1) != ids.size(1) or hidden.size(1) != ids.size(1):
        raise ValueError("Invalid P-EAGLE positions")
    mask = positions[:, None, None, :stop] <= pos[:, None, :, None]
    return ids, hidden, pos, mask


def forward(m, inputs, cache, width):
    ids, features, pos, mask = inputs
    x = m.fc(features)
    rot = m.rotary(x, pos)
    layer = m.layers[0]
    first = torch.cat((layer.input_layernorm(m.embed_tokens(ids)), layer.hidden_norm(x)), dim=-1)
    args = dict(position_embeddings=rot, position_ids=pos, attention_mask=mask,
                past_key_values=cache, use_cache=True)
    z, _ = layer.self_attn(hidden_states=first, **args)
    x = x + z
    x = x + layer.mlp(layer.post_attention_layernorm(x))
    for layer in m.layers[1:]:
        x = layer(x, **args)
    return m.lm_head(m.norm(x[:, -width:]))


class PEagleDraft:
    def __init__(self, model, width=WIDTH):
        self.model, self.width = model, width

    def collect(self, out, n):
        self.features = torch.cat([out.hidden_states[i][:, :n] for i in TAPS], dim=-1)

    def begin(self, tokens, output, positions, prefix_size):
        from transformers import DynamicCache
        self.cache = DynamicCache()
        self.positions = positions
        self.collect(output, prefix_size)

    def propose(self, tokens, start):
        cur = self.cache.get_seq_length()
        inputs = pack(tokens, self.features, self.model.mask_hidden, cur, start,
                      self.positions, self.width)
        scores = forward(self.model, inputs, self.cache, self.width)
        self.cache.crop(start)
        if self.cache.get_seq_length() != start:
            raise ValueError("P-EAGLE retained speculative rows")
        return Block(scores.argmax(-1), None), False

    def update(self, output, block, proposal, target_ids, n, committed):
        self.collect(output, n)
