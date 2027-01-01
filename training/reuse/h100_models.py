"""Train fresh seven-token drafters on shared multi-turn Qwen conversations."""
from __future__ import annotations

import inspect
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import matched_compact, matched_deepspec
from .h100_corpus import ANCHORS, WIDTH, windows
from .l40s_spine import DSpine, Preset, capture
from .supervision import weights

COMPACT_ROWS = 512
DEEPSPEC_BLOCKS = 32


def _new_deepspec(method, teacher, snapshot, recipe, build_config, factory):
    # Resolve the cap before model construction. The single-reply adapter fixes it at 64.
    recipe.target_model_name_or_path = str(snapshot)
    recipe.num_anchors = ANCHORS
    config = build_config(target_config=teacher.config, model_args=recipe)
    config.num_anchors = ANCHORS
    config._attn_implementation = "sdpa"
    model = factory(config)
    if (model.block_size != WIDTH or model.config.num_anchors != ANCHORS
            or (model.markov_head is not None) != (method == "dspark")
            or (model.confidence_head is not None) != (method == "dspark")):
        raise ValueError("Unexpected DeepSpec block, anchor count or heads")
    model.recipe = recipe
    matched_deepspec._share(model, teacher)
    return model.to(device=model.head.device, dtype=torch.bfloat16).train()


def build(method, teacher, root, snapshot):
    """Share the frozen Qwen vocabulary and initialize a fresh trainable drafter."""
    if method not in ("compact", "dspine", "dspark", "dflash"):
        raise ValueError("Unknown drafter")
    teacher.eval().requires_grad_(False)
    if method == "compact":
        return matched_compact.build(method, teacher, root, snapshot)
    if method == "dspine":
        cfg = Preset(slots=WIDTH + 1, anchors=ANCHORS)
        return DSpine(teacher, teacher.get_input_embeddings().weight.device, cfg, share_frozen=True)

    repo = matched_deepspec.source(Path(root)).resolve()
    from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel, build_draft_config
    from deepspec.utils import load_config
    if Path(inspect.getfile(Qwen3DSparkModel)).resolve() != repo / "deepspec/modeling/dspark/qwen3/modeling.py":
        raise ValueError("Another DeepSpec checkout is active")
    recipe = load_config(repo / "config" / method / f"{method}_qwen3_8b.py").model
    return _new_deepspec(method, teacher, snapshot, recipe, build_draft_config, Qwen3DSparkModel)


def _prefix_sum(logits, teacher_lp, lookup, top, feature_loss, weight):
    """Recompute only the FP32 vocabulary loss during backward."""
    lp = teacher_lp.index_select(0, lookup)
    logq = F.log_softmax(logits.float(), dim=-1)
    kl = (lp.exp() * (lp - logq)).sum(-1)
    hard = -logq.gather(-1, top[:, None]).squeeze(-1)
    return (weight * (.75 * kl + .25 * hard + .25 * feature_loss)).sum()


def _compact(model, teacher, ids, starts, positions, valid):
    features, final = capture(teacher, ids, model.c.taps, ids.device)
    head = teacher.get_output_embeddings()
    rows, slots = valid.nonzero(as_tuple=True)
    # The teacher state at t predicts label t+1. Overlapping windows share that state.
    index, lookup = torch.unique(positions[rows, slots] - 1, return_inverse=True)
    with torch.no_grad():
        hidden = final[index]
        previous = teacher.get_input_embeddings()(ids[0, index])
        scores = head(hidden)
        winners = scores.argmax(-1)
        teacher_lp = F.log_softmax(scores.float(), dim=-1)
        del scores
        top = winners[lookup]
        grid = torch.zeros_like(positions)
        grid[rows, slots] = top
        weight = weights(grid, ids[0, positions], valid, "prefix")[rows, slots]

    # Each tap has its own RMS normalization. Compact mixes all seven slots jointly.
    memory = model.memory(features.split(model.c.target, dim=-1))
    pred = model(memory, starts, teacher.get_input_embeddings()(ids[0, starts]))[rows, slots]
    feature_loss = 1 - F.cosine_similarity(pred.float(), hidden[lookup].float(), dim=-1)
    parts = []
    for start in range(0, len(pred), COMPACT_ROWS):
        part = slice(start, start + COMPACT_ROWS)
        query = pred[part]
        mapping = lookup[part]
        logits = head(query) + model.correction_for(previous[mapping], query)
        parts.append(checkpoint(_prefix_sum, logits, teacher_lp, mapping, top[part],
                                feature_loss[part], weight[part], use_reentrant=False,
                                preserve_rng_state=False))
    return torch.stack(parts).sum() / weight.sum()


def _deepspec(model, teacher, ids, starts, positions, valid):
    features, final = capture(teacher, ids, model.target_layer_ids, ids.device)
    hidden = checkpoint(matched_deepspec._hidden, model, features[None], ids[0, starts], starts,
                        use_reentrant=False).reshape(1, len(starts), WIDTH, -1)
    labels = ids[0, positions]
    previous = torch.cat((ids[0, starts, None], labels[:, :-1]), dim=1)
    total = {}
    for start in range(0, len(starts), DEEPSPEC_BLOCKS):
        part = slice(start, start + DEEPSPEC_BLOCKS)
        terms = checkpoint(matched_deepspec._terms, model, hidden[:, part],
                           final[positions[part] - 1][None], previous[None, part],
                           labels[None, part], valid[None, part], use_reentrant=False)
        for key, value in terms.items():
            total[key] = total.get(key, 0) + value
    return matched_deepspec._reduce(model, total)


def loss(method, model, teacher, ids, mask, starts, progress):
    """Return one differentiable conversation loss. The caller averages conversations."""
    if (ids.shape != mask.shape or ids.dtype != torch.long or ids.device != mask.device
            or teacher.training or teacher.get_output_embeddings().weight.requires_grad
            or teacher.get_input_embeddings().weight.requires_grad or not 0 <= progress <= 1):
        raise ValueError("Expected aligned tokens, a frozen teacher and progress in [0, 1]")
    positions, valid = windows(mask, starts)
    if method == "compact":
        return _compact(model, teacher, ids, starts, positions, valid)
    if method == "dspine":
        # Experiment A normalizes DSpine's summed objective by its valid label count.
        return model(teacher, ids, mask, progress, starts=starts) / valid.sum()
    if method in ("dspark", "dflash"):
        return _deepspec(model, teacher, ids, starts, positions, valid)
    raise ValueError("Unknown drafter")
