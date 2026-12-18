"""Train the two pinned DeepSpec Qwen3 block-7 recipes on shared assistant starts."""
from __future__ import annotations

import inspect
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from .artifacts import source
from .l40s_spine import capture

WIDTH, LIMIT = 7, 64


def _share(model, teacher):
    """Keep the frozen vocabulary matrices out of model.parameters() and checkpoints."""
    for layer, module in ((model.embed_tokens, teacher.get_input_embeddings()),
                          (model.lm_head, teacher.get_output_embeddings())):
        weight = module.weight
        if weight.requires_grad or weight.shape != layer.weight.shape or weight.dtype != torch.bfloat16:
            raise ValueError("Expected a frozen BF16 Qwen vocabulary matrix")
        del layer.weight
        layer.register_buffer("weight", weight.detach(), persistent=False)
    model.head = model.lm_head.weight


def build(method, teacher, root, snapshot):
    if method not in ("dspark", "dflash"):
        raise ValueError("Expected dspark or dflash")
    repo = source(Path(root)).resolve()
    from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel, build_draft_config
    from deepspec.utils import load_config
    if Path(inspect.getfile(Qwen3DSparkModel)).resolve() != repo / "deepspec/modeling/dspark/qwen3/modeling.py":
        raise ValueError("Another DeepSpec checkout is active")
    recipe = load_config(repo / "config" / method / f"{method}_qwen3_8b.py").model
    recipe.target_model_name_or_path = str(snapshot)
    recipe.num_anchors = LIMIT
    config = build_draft_config(target_config=teacher.config, model_args=recipe)
    # Use a dense boolean SDPA mask for the actual number of starts in each reply.
    config._attn_implementation = "sdpa"
    model = Qwen3DSparkModel(config)
    if (model.block_size != WIDTH or (model.markov_head is not None) != (method == "dspark")
            or (model.confidence_head is not None) != (method == "dspark")):
        raise ValueError("Unexpected DeepSpec block or heads")
    model.recipe = recipe
    _share(model, teacher)
    return model.to(device=model.head.device, dtype=torch.bfloat16).train()


def _targets(row, ids, mask, starts):
    """Return first-through-seventh labels and a mask for missing tail positions."""
    prompt, answer = row["prompt_ids"], row["completion_ids"]
    p, n = len(prompt), len(answer)
    if (p < 1 or n < 2 or ids.shape != (1, p + n) or mask.shape != ids.shape
            or starts.shape != (min(LIMIT, n - 1),)
            or any(x.device != ids.device or x.dtype != torch.long for x in (ids, mask, starts))
            or not torch.equal(ids[0], ids.new_tensor(prompt + answer))
            or not torch.equal(mask[0], mask.new_tensor([0]*p + [1]*n))
            or starts.unique().numel() != starts.numel()
            or not ((starts >= p) & (starts < p+n-1)).all()):
        raise ValueError("Inconsistent assistant starts, tokens or supervision mask")
    positions = starts[:, None] + torch.arange(1, WIDTH+1, device=ids.device)
    return positions.clamp_max(p+n-1), positions < p+n


def _mask(starts, length):
    """Each query can see earlier context and all seven slots of its own block."""
    seq = torch.arange(length, device=starts.device)
    blocks = torch.arange(len(starts), device=starts.device).repeat_interleave(WIDTH)
    visible = seq[None, :] < starts[blocks, None]
    return torch.cat((visible, blocks[:, None] == blocks[None, :]), dim=1)[None, None]


def _hidden(model, features, anchor, starts=None):
    """Run multiple isolated blocks for training or one full-history block for evaluation."""
    length = features.shape[1]
    noise = anchor.new_full((len(anchor), WIDTH), model.mask_token_id)
    noise[:, 0] = anchor
    positions = torch.arange(length, device=anchor.device)
    if starts is None:
        attention = None
        positions = torch.arange(length + WIDTH, device=anchor.device)
    else:
        attention = _mask(starts, length)
        offsets = torch.arange(WIDTH, device=anchor.device)
        positions = torch.cat((positions, (starts[:, None] + offsets).flatten()))
    return model._forward_backbone(
        noise_embedding=model.embed_tokens(noise.view(1, -1)), position_ids=positions[None],
        target_hidden_states=features, attention_mask=attention, is_causal=False)


def _terms(model, hidden, target_hidden, previous, labels, valid):
    """Accumulate native per-position numerators before normalizing the entire reply."""
    from deepspec.modeling.dspark.common import DSparkForwardOutput
    from deepspec.modeling.dspark.loss import _collect_local_terms
    from deepspec.utils.metrics import reset

    logits = model.compute_logits(hidden)
    confidence = target = None
    if model.markov_head is not None:
        logits = model.markov_head.apply_block_logits(logits, token_ids=previous, hidden_states=hidden)
        confidence = model.predict_confidence_step(hidden, prev_token_ids=previous)
        target = model.compute_logits(target_hidden)
    outputs = DSparkForwardOutput(
        draft_logits=logits, target_ids=labels, eval_mask=valid,
        block_keep_mask=valid[..., 0], confidence_pred=confidence, aligned_target_logits=target)
    try:
        terms, _ = _collect_local_terms(outputs=outputs, loss_decay_gamma=model.recipe.loss_decay_gamma,
                                        l1_loss_alpha=model.recipe.l1_loss_alpha)
        return terms
    finally:
        reset()


def _reduce(model, terms):
    # These are the exact single-rank calls used by compute_dspark_loss.
    from deepspec.modeling.dspark.loss import _all_reduce_loss_denominators, _build_loss
    den = _all_reduce_loss_denominators(terms, world_size=1)
    return _build_loss(loss_terms=terms, global_denominators=den, world_size=1,
                       ce_loss_alpha=model.recipe.ce_loss_alpha, l1_loss_alpha=model.recipe.l1_loss_alpha,
                       confidence_head_alpha=model.recipe.confidence_head_alpha,
                       has_confidence=model.confidence_head is not None)


def loss(model, teacher, row, ids, mask, starts):
    """Score one reply. The caller averages these losses over the effective batch."""
    positions, valid = _targets(row, ids, mask, starts)
    features, final = capture(teacher, ids, model.target_layer_ids, ids.device)
    hidden = checkpoint(_hidden, model, features[None], ids[0, starts], starts,
                        use_reentrant=False).reshape(1, len(starts), WIDTH, -1)
    labels = ids[0, positions]
    previous = torch.cat((ids[0, starts, None], labels[:, :-1]), dim=1)
    # Limit each live vocabulary projection to 56 positions and replay it in backward.
    total = {}
    for i in range(0, len(starts), 8):
        part = slice(i, i+8)
        terms = checkpoint(_terms, model, hidden[:, part], final[positions[part]-1][None],
                           previous[None, part], labels[None, part], valid[None, part],
                           use_reentrant=False)
        for key, value in terms.items():
            total[key] = total.get(key, 0) + value
    return _reduce(model, total)


@torch.inference_mode()
def propose(model, teacher, pre, anchor):
    """Draft seven greedy predictions from the prefix, then the confirmed anchor."""
    if anchor.shape != (1,) or anchor.dtype != torch.long:
        raise ValueError("Expected one confirmed token")
    features = torch.cat([pre.hidden_states[i+1] for i in model.target_layer_ids], dim=-1)
    hidden = _hidden(model, features, anchor)
    tokens, logits = model.sample_draft_tokens(
        model.compute_logits(hidden), first_prev_token_ids=anchor,
        hidden_states=hidden, temperature=0.)
    if tokens.shape != (1, WIDTH) or not torch.isfinite(logits).all():
        raise ValueError("Invalid DeepSpec predictions")
    return tokens[0]
