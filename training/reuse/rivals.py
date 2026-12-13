"""Adapt the released xPress and DSpine checkpoints to the same Qwen verifier.

These runs share attention, teacher, sampler and cache policy. They measure the
released weights under those choices. Serving-engine speed needs its own test.
"""
from __future__ import annotations

import importlib.util
import json
import sys

import torch

from .decode import Block, ParallelDraft
from .peers import resolve_peer
from .spine import Bridge
from .wide import author_class


def _module(name, file):
    spec = importlib.util.spec_from_file_location("hpml_peer_"+name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _head_weights(state, prefix):
    if not state or any(not k.startswith(prefix) for k in state):
        raise ValueError("Unexpected tensors outside the backbone")
    return {k.removeprefix(prefix): v for k, v in state.items()}


def load_rival(root, key, target, device="cuda"):
    from safetensors.torch import load
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    path, source, rev = resolve_peer(root, key)
    conf = json.loads((path/"config.json").read_text())
    cfg = Qwen3Config.from_dict(conf)
    cfg._attn_implementation = "sdpa"
    backbone = author_class(root)
    with torch.device("meta"):
        model = backbone(cfg)
    # Rotary frequencies are nonpersistent buffers. Recreate them in float32.
    model.rotary_emb = Qwen3RotaryEmbedding(cfg)
    state = load((path/"model.safetensors").read_bytes())
    base = {k: state.pop(k) for k in model.state_dict()}
    if (set(k for k in base if not k.startswith("layers.")) != {"fc.weight", "hidden_norm.weight", "norm.weight"}
            or len(model.layers) != 5 or any(v.dtype != torch.bfloat16 for v in base.values())
            or model.target_layer_ids != [1, 9, 17, 25, 33]
            or model.mask_token_id != 151669 or model.block_size != 16):
        raise ValueError(f"Unexpected Qwen draft weights: {len(base)} {model.target_layer_ids} {model.mask_token_id}")
    model.load_state_dict(base, strict=True, assign=True)
    model.eval().requires_grad_(False).to(device)
    if key == "xpress":
        if [conf[k] for k in ("xpress_block_size", "xpress_rank", "xpress_mlp_hidden",
                              "xpress_num_passes", "xpress_topc")] != [16, 256, 512, 6, 512]:
            raise ValueError("Unrecognized xPress release")
        module = _module(key, source/"vllm_xpress/src/vllm/model_executor/models/xpress_head.py")
        head = module.XPressRefinerHead(151936, 4096, 16, rank=256, mlp_hidden=512).bfloat16()
        sd = _head_weights(state, "xpress_head.")
        if sd.keys() != head.HYBRID_KEY_MAP.keys():
            raise ValueError("Incompatible xPress hybrid head")
        head.load_hybrid_state_dict(sd)
        head.eval().requires_grad_(False).to(device)
        head._latent_fn = head._refine_latent  # eager execution for the common harness
    elif key == "dspine":
        if (not conf["dflash_config"]["draft_block_causal"]
                or any(int(state.pop(k)) != 1 for k in ("draft_block_causal_version", "last_write_refine_version"))):
            raise ValueError("Incompatible DSpine release")
        module = _module(key, source/"sglang_dspine/kernels/dspine.py")
        sd = _head_weights(state, "selected_prefix_bridge.")
        head = Bridge({k: v.to(device) for k, v in sd.items()}, model,
                      target.get_output_embeddings(), module)
    else:
        raise ValueError(key)
    return (model, head), rev


def block_visibility(positions, start, width):
    """Context and anchor are visible to every query. Each query can see itself."""
    if positions.shape[0] != 1 or start < 1 or width < 2 or start+width > positions.shape[1]:
        raise ValueError("Invalid causal block")
    return positions[:, None, None, :start+width] <= positions[:, None, start:start+width, None]


class RivalDraft(ParallelDraft):
    def __init__(self, parts, key, policy, target, *, replay_depth=15):
        model, self.refiner = parts
        if replay_depth != 15 and (key != "dspine" or replay_depth not in (23, 31)
                                   or next(model.parameters()).device.type != "cpu"):
            raise ValueError("Extended DSpine blocks require the CPU replay")
        super().__init__(model, "fresh", width=1+replay_depth)
        if key not in {"xpress", "dspine"} or policy not in (("fresh", "full") if key == "xpress" else ("fresh",)):
            raise ValueError((key, policy))
        self.key, self.mode = key, policy
        self.embed = target.get_input_embeddings()
        self.head = target.get_output_embeddings()

    def predict(self, tokens, start, ctx, cache, positions):
        cur = cache.get_seq_length()
        if cur+ctx.size(1) != start or start < 1:
            raise ValueError("Missing committed context")
        ids = tokens.new_full((1, self.width), self.model.mask_token_id)
        ids[:, 0] = tokens[:, start]
        pos = positions[:, cur:start+self.width]
        x = self.embed(ids)
        model = self.model
        if self.key == "xpress":
            h = model(target_hidden=ctx, noise_embedding=x, position_ids=pos,
                      past_key_values=cache, use_cache=True, is_causal=False)
            result = self.refiner.jacobi_refine_greedy(
                base_logits_full=self.head(h), h_full=h, anchor_ids=ids[:, 0],
                tok_am1_ids=tokens[:, start-1], num_passes=6,
                candidate_topc=512 if self.mode == "fresh" else 0)
        else:
            mask = block_visibility(positions, start, self.width)
            memory = model.hidden_norm(model.fc(ctx))
            rope = model.rotary_emb(x, pos)
            for i, layer in enumerate(model.layers):
                x = layer(hidden_states=x, target_hidden=memory, attention_mask=mask,
                          position_ids=pos, past_key_value=cache, use_cache=True,
                          position_embeddings=rope, is_causal=False)
                x, stash = self.refiner.write_layer(x, ids, i)
            h = model.norm(x)
            result = self.refiner.select(self.head(h[:, 1:])[0], stash, ids)
        if result.shape != (1, self.width-1) or cache.get_seq_length() != start+self.width:
            raise RuntimeError("Unexpected draft block shape or cache length")
        cache.crop(start)
        return result, h

    def propose(self, tokens, start):
        ctx, = self.slices
        self.slices.clear()
        result, _ = self.predict(tokens, start, ctx, self.cache, self.positions)
        return Block(result, None), False
