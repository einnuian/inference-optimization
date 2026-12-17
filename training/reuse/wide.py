"""Secondary development experiment. Keep Qwen's verification and caps fixed."""
from __future__ import annotations

import importlib.util

import torch

from ..acquire_released import checked_source, load_catalog
from .decode import Block, ParallelDraft, decode_head
from .extension import CORE, visibility


def author_class(root):
    path = root / "sources/dflash"
    checked_source(path, load_catalog()["sources"]["dflash"])
    spec = importlib.util.spec_from_file_location("hpml_author_model", path / "dflash/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DFlashDraftModel


def author(root, path, device="cuda"):
    model, details = author_class(root).from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        output_loading_info=True, disable_mmap=True)
    if (model.block_size != 16 or model.mask_token_id != 151669
            or model.target_layer_ids != [1, 9, 17, 25, 33]
            or any(details.get(k) for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"])):
        raise ValueError(f"Unexpected original DFlash weights: {details}")
    return model.eval().requires_grad_(False).to(device)


class AuthorDraft(ParallelDraft):
    """Original DFlash uses row zero for the anchor. The remaining 15 rows give guesses."""

    def __init__(self, model, target):
        super().__init__(model, "fresh", width=16)
        self.embed = target.get_input_embeddings()
        self.head = target.get_output_embeddings()

    def propose(self, tokens, start):
        ctx, = self.slices
        self.slices.clear()
        cur = self.cache.get_seq_length()
        if cur+ctx.size(1) != start:
            raise RuntimeError("DFlash cache length mismatch")
        ids = tokens.new_full((1, 16), self.model.mask_token_id)
        ids[:, 0] = tokens[:, start]
        hidden = self.model(
            target_hidden=ctx, noise_embedding=self.embed(ids),
            position_ids=self.positions[:, cur:start+16],
            past_key_values=self.cache, use_cache=True, is_causal=False)
        self.cache.crop(start)
        logits = self.model.compute_logits(hidden[:, 1:], self.head)
        return Block(logits.argmax(-1), None), False


def prefix_maps(index):
    """Compose all predecessor-to-successor maps in logarithmic depth.

    index[b,t,i] gives slot t's candidate index if the preceding index was i.
    One anchor at slot 0 suffices. The index of that anchor is zero.
    """
    n = index.size(1)
    if n < 1:
        raise ValueError("Empty draft")
    step = 1
    while step < n:
        right = index[:, step:].gather(-1, index[:, :-step])
        index = torch.cat((index[:, :step], right), dim=1)
        step *= 2
    return index[:, :, :1]


def indexed(model, base, anchor, k=64):
    """Keep k tokens per slot, then solve the restricted first-order chain.

    Restricting candidates can change predictions. The verifier always scores
    the actual proposed tokens using the complete target vocabulary.
    """
    head = model.markov_head
    if head.markov_head_type != "vanilla" or not 1 <= k <= base.size(-1):
        raise ValueError("Requires a vanilla first-order head and valid candidate count")
    choices = base.topk(k, dim=-1, sorted=False).indices
    return restricted(head, base, anchor, choices)


def restricted(head, base, anchor, choices):
    """Score each pair on the candidate grids using the unmodified base logits."""
    choices = choices.sort(dim=-1).values
    k = choices.size(-1)
    unary = base.gather(-1, choices)
    prev = torch.cat((anchor[:, None, None].expand(-1, 1, k), choices[:, :-1]), dim=1)
    v = head.markov_w2.weight.index_select(0, choices.reshape(-1)).view(*choices.shape, -1)
    scores = head.markov_w1(prev) @ v.transpose(-1, -2) + unary.unsqueeze(-2)
    best = prefix_maps(scores.argmax(-1))
    return choices.gather(-1, best).squeeze(-1)


class WideDraft(ParallelDraft):
    def __init__(self, model, policy, latency=None):
        mode, width, method = policy.split("-")
        super().__init__(model, "fresh", int(width))
        if mode not in ("open", "read", "tail", "stair", "last") or not CORE <= self.width <= 15:
            raise ValueError(policy)
        if mode == "last" and (self.width == CORE or method != "full"):
            raise ValueError("The final-score control needs extra slots and a full head")
        if (method not in ("full", "index", "half", "schedule", "union")
                or (method != "full" and model.markov_head is None)):
            raise ValueError(policy)
        self.allow_empty = method in ("half", "schedule")
        if method == "schedule" and (latency is None or len(latency) <= self.width):
            raise ValueError("Profile verification costs before scheduling")
        self.mode, self.method, self.latency = mode, method, latency

    def begin(self, tokens, output, positions, prefix_size):
        super().begin(tokens, output, positions, prefix_size)
        self.mask = None
        if self.mode not in {"open", "last"}:
            # Slice a suffix containing 'start' history columns and all noise columns.
            self.mask = torch.ones(1, 1, self.width, positions.size(1),
                                   device=positions.device, dtype=torch.bool)
            self.mask[:, :, :, -self.width:] = visibility(self.width, self.mode, positions.device)

    def propose(self, tokens, start):
        ctx, = self.slices
        self.slices.clear()
        cur = self.cache.get_seq_length()
        n = CORE if self.mode == "last" else self.width
        if cur+ctx.size(1) != start:
            raise RuntimeError("Draft cache length mismatch")
        noise = tokens.new_full((1, n), self.model.mask_token_id)
        noise[:, 0] = tokens[:, start]
        y = self.model._forward_backbone(
            target_hidden_states=ctx, noise_embedding=self.model.embed_tokens(noise),
            position_ids=self.positions[:, cur:start+n],
            attention_mask=None if self.mask is None else self.mask[..., -start-n:],
            past_key_values=self.cache, use_cache=True, is_causal=False)
        self.cache.crop(start)
        base = self.model.compute_logits(y)
        if self.method == "union":
            from .hint import predict
            ids = predict(self.model.markov_head, base, noise[:, 0])
        else:
            decoder = indexed if self.method == "index" else decode_head
            ids = decoder(self.model, base, noise[:, 0])
        if self.allow_empty:
            from .schedule import trim
            ids = trim(self.model, y, noise, ids, self.method, self.latency)
        if self.mode == "last":
            # Control for the contribution of extra queries versus more head steps.
            repeat = base[:, -1:].expand(-1, self.width-CORE, -1)
            ids = torch.cat([ids, decode_head(self.model, repeat, ids[:, -1])], dim=1)
        return Block(ids, None), False


WIDE = ("fresh", "open-7-index", "read-15-full", "read-15-index", "open-15-full",
        "open-15-index", "stair-15-index", "tail-15-index", "last-15-full",
        "tail-15-full", "stair-11-full", "stair-15-full")


LENGTHS = ("fresh", "open-7-half", "open-7-schedule", "last-15-full", "open-15-full",
           "stair-15-full", "stair-15-schedule", "stair-15-index", "stair-15-union")
