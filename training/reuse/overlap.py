"""Adapt the published DSpark objective to Compact's existing predecessor features."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..refresh_warmup import sample_cuts
from .compact import Compact, Config, rms
from .supervision import positions

DECAY, CE, L1, CONFIDENCE = 4., .1, .9, 1.


class OverlapDraft(Compact):
    """The additional head predicts overlap from the slot and its predecessor."""
    def __init__(self, c=Config()):
        super().__init__(c)
        # Initialize last so a common seed preserves every shared parameter.
        self.confidence = nn.Linear(c.target + c.rank, 1)

    def previous(self, embedding):
        return rms(self.bias_in(rms(embedding)))

    def correction(self, preceding):
        return self.bias_out(self.previous(preceding))

    def confidence_logits(self, prediction, latent):
        return self.confidence(torch.cat([prediction, latent.to(prediction.dtype)], -1)).squeeze(-1)


def sample_positions(length, cap, seed, cursor, rule):
    """A cut indexes the first answer token predicted by its block."""
    if rule == "matched":
        return sample_cuts(length, cap, seed, cursor)
    if rule != "assistant" or length < 2:
        raise ValueError("An assistant anchor requires two adjacent answer tokens")
    return [i + 1 for i in sample_cuts(length - 1, cap, seed, cursor)]


def slot_weights(valid):
    j = torch.arange(valid.size(-1), device=valid.device, dtype=torch.float32)
    return valid.float() * torch.exp(-j / DECAY)


def components(logits, target, ids, confidence, weights, *, native_precision=False):
    """Per-turn sums. The soft label has no gradient into the distributions."""
    # DeepSpec passes the BF16 logits straight into cross-entropy. Mixed-precision
    # training keeps the original FP32 cross-entropy on the same scores.
    ce_scores = logits if native_precision else logits.float()
    ce = F.cross_entropy(ce_scores.flatten(0, 1), ids.flatten(), reduction="none").view_as(ids)
    p = target.detach().float().softmax(-1)
    q = logits.float().softmax(-1)
    distance = (q - p).abs().sum(-1)
    overlap = (1 - .5 * distance.detach()).clamp(0, 1)
    bce = F.binary_cross_entropy_with_logits(confidence.float(), overlap, reduction="none")
    sums = torch.stack([(weights * v).sum() for v in (ce, distance, bce)])
    error = ((confidence.detach().float().sigmoid() - overlap).abs() * weights).sum()
    return sums, error


def objective(sums, denominator):
    ce, distance, bce = sums / (denominator + 1e-6)
    return CE * ce + L1 * distance + CONFIDENCE * bce


def prepare_turn(model, target, row, cuts):
    """Read Qwen once. The first prediction sees only earlier features and the anchor."""
    prefix, answer = row["prompt_ids"], row["completion_ids"]
    device = next(model.parameters()).device
    ids = torch.tensor(prefix + answer, device=device)
    anchors, index, valid = positions(len(prefix), len(answer), cuts, model.c.slots, device)
    with torch.no_grad():
        result = target.model(input_ids=ids[None], use_cache=False, output_hidden_states=True)
        features = [result.hidden_states[i+1][0].detach() for i in model.c.taps]
        teacher = result.last_hidden_state[0][index].detach()
        previous = target.get_input_embeddings()(ids[index])
        del result
    prediction = model(model.memory(features), anchors, previous[:, 0])
    latent = model.previous(previous)
    return prediction, latent, teacher, ids[index+1], valid


def backward_turn(model, target, row, cuts, batch, chunk=64, *, separate=False):
    """Limit live vocabulary tensors while preserving the complete turn's denominator.

    Differentiate each readout chunk once. Rejoin its derivatives at the hidden
    states and backpropagate through the shared compact backbone only once.
    """
    if chunk < 1 or batch < 1:
        raise ValueError("Positive batch and chunk sizes required")
    head = target.get_output_embeddings()
    if any(p.requires_grad for p in head.parameters()):
        raise ValueError("The output projection must remain frozen")
    device = next(model.parameters()).device.type
    native = next(model.parameters()).dtype == torch.bfloat16
    mixed = not native and (device == "cuda" or head.weight.dtype == torch.bfloat16)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
        pred, latent, teacher, actual, valid = prepare_turn(model, target, row, cuts)
    weights = slot_weights(valid)
    mass = weights.sum()
    grad_pred, grad_latent = torch.empty_like(pred), torch.empty_like(latent)
    totals = []
    for a in range(0, len(cuts), chunk):
        rows = slice(a, a+chunk)
        x = pred[rows].detach().requires_grad_(True)
        z = latent[rows].detach().requires_grad_(True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
            gold = head(teacher[rows])
            logits = head(x) + model.bias_out(z)
            # The optional control trains the same confidence head while
            # blocking its gradient at both shared inputs.
            conf = (model.confidence_logits(x.detach(), z.detach()) if separate
                    else model.confidence_logits(x, z))
            sums, error = components(logits, gold, actual[rows], conf, weights[rows], native_precision=native)
            loss = objective(sums, mass)
        (loss / batch).backward()
        grad_pred[rows], grad_latent[rows] = x.grad, z.grad
        totals.append(torch.cat([sums.detach(), error[None]]))
        del logits, gold, loss, conf, sums
    torch.autograd.backward((pred, latent), (grad_pred, grad_latent))
    sums = torch.stack(totals).sum(0)
    return torch.cat([objective(sums[:3], mass)[None], sums/(mass+1e-6),
                      valid.sum().float()[None], mass[None]])
