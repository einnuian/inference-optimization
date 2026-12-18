"""Train Compact with the shared assistant anchors and the original prefix objective."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .compact import Compact, CompactDraft
from .decode import decode_head
from .supervision import loss_and_stats, prepare


def build(method, teacher, root, snapshot):
    """Initialize the original Compact parameters on the CPU before BF16 conversion."""
    if method != "compact":
        raise ValueError("Expected compact")
    teacher.eval().requires_grad_(False)
    head = teacher.get_output_embeddings().weight
    embed = teacher.get_input_embeddings().weight
    model = Compact()
    if (head.shape != (model.c.vocab, model.c.target) or embed.shape != head.shape
            or head.dtype != torch.bfloat16 or embed.dtype != head.dtype or embed.device != head.device):
        raise ValueError("Compact requires aligned BF16 Qwen embeddings and output head")
    return model.to(device=head.device, dtype=torch.bfloat16)


def _cuts(row, ids, mask, starts):
    """Convert confirmed token positions to the first predicted answer offsets."""
    prompt, answer = row["prompt_ids"], row["completion_ids"]
    expected_mask = [0]*len(prompt) + [1]*len(answer)
    if (ids.dtype != torch.long or starts.dtype != torch.long or mask.dtype != torch.long
            or ids.device != mask.device or ids.device != starts.device or starts.ndim != 1
            or row["assistant_loss_mask"] != expected_mask
            or not torch.equal(ids, ids.new_tensor([prompt + answer]))
            or not torch.equal(mask, mask.new_tensor([expected_mask]))):
        raise ValueError("Misaligned tokens, mask or starts")
    cuts = (starts + 1 - len(prompt)).tolist()
    if (not 1 <= len(cuts) <= 64 or len(set(cuts)) != len(cuts)
            or min(cuts) < 0 or max(cuts) >= len(answer)):
        raise ValueError("Require distinct starts that predict assistant tokens")
    return cuts


def loss(model, teacher, row, ids, mask, starts):
    """Return one weighted per-reply mean and recompute vocabulary scores on backward."""
    cuts = _cuts(row, ids, mask, starts)
    head = teacher.get_output_embeddings()
    if teacher.training or head.weight.requires_grad:
        raise ValueError("Freeze Qwen and use evaluation mode for the target")
    tensors = prepare(model, teacher, row, cuts)

    def score(prediction, previous, hidden, target, actual, valid):
        logits = head(prediction) + model.correction_for(previous, prediction)
        value, stats = loss_and_stats(prediction, logits, hidden, target, actual, valid, "prefix")
        # Each window has a first-label weight of 1.5. Recombine by weight mass
        # so truncated windows and rows after a teacher disagreement retain their weights.
        return value * stats[7], stats[7]

    parts = [checkpoint(score, *part, use_reentrant=False, preserve_rng_state=False)
             for part in zip(*(t.split(16) for t in tensors))]
    numerator, denominator = zip(*parts)
    return torch.stack(numerator).sum() / torch.stack(denominator).sum()


@torch.inference_mode()
def propose(model, teacher, pre, anchor):
    """Use Compact's deployed fresh chain with seven greedy predecessor corrections."""
    draft = CompactDraft(model, teacher, "fresh")
    features = [pre.hidden_states[i+1][0, -model.c.window:] for i in model.c.taps]
    memory = model.memory(features)
    hidden = model(memory, anchor.new_tensor([len(memory)]), draft.embed(anchor))
    logits = draft.logits(hidden)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite Compact scores")
    return decode_head(draft, logits, anchor)[0]
