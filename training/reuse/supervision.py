"""Dense supervision at sampled answer transitions, with explicit prefix alignment."""
from __future__ import annotations

import hashlib
import random

import torch
from torch.nn import functional as F

from ..refresh_warmup import sample_cuts


def validation_cut(row, index, seed=42):
    # Identical to train_reserve.validate(... validation_clean_anchors=1).
    raw = hashlib.sha256(f"{seed}/validation/{row['id']}".encode()).digest()
    val_seed = int.from_bytes(raw[:8], "big") % (2**63 - 1)
    return sample_cuts(len(row["completion_ids"]), 1, val_seed, index)


def selection(rows, n, seed=42):
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    return indices[:n]


def positions(prefix_length, answer_length, cuts, slots, device):
    if prefix_length < 1 or not cuts or min(cuts) < 0 or max(cuts) >= answer_length:
        raise ValueError("The first predicted position must be an assistant token")
    anchors = prefix_length - 1 + torch.tensor(cuts, device=device, dtype=torch.long)
    pred = anchors[:, None] + torch.arange(slots, device=device)
    last = prefix_length + answer_length - 2
    return anchors, pred.clamp_max(last), pred <= last


def weights(teacher_top, actual, valid, mode):
    """Keep auxiliary later-slot learning when teacher-forced history diverges."""
    x = torch.arange(actual.size(1), device=actual.device)
    if mode == "uniform":
        return valid.float()
    if mode != "prefix":
        raise ValueError(mode)
    same = (teacher_top == actual) & valid
    consistent = F.pad(same[:, :-1].float().cumprod(1), (1, 0), value=1.)
    return valid.float() * torch.exp(-x.float()/2.5) * (1 + 0.5*(x == 0)) * (0.25 + 0.75*consistent)


def loss_and_stats(prediction, draft, hidden, teacher, actual, valid, mode="prefix"):
    target = teacher.float()
    top = target.argmax(-1)
    w = weights(top, actual, valid, mode)
    logq = F.log_softmax(draft.float(), dim=-1)
    lp = F.log_softmax(target, dim=-1)
    kl = (lp.exp() * (lp - logq)).sum(-1)
    hard = -logq.gather(-1, top.unsqueeze(-1)).squeeze(-1)
    features = 1 - F.cosine_similarity(prediction.float(), hidden.float(), dim=-1)
    score = .75*kl + .25*hard + .25*features
    objective = (w*score).sum() / w.sum().clamp_min(1.)
    with torch.no_grad():
        match = (top == draft.argmax(-1)) & valid
        # Independent of the training objective, so both loss arms share the metric.
        raw_kl = (kl*valid).sum()/valid.sum().clamp_min(1)
        summary = torch.stack([objective.detach(), raw_kl,
                               match[:, 0].sum().float(), valid[:, 0].sum().float(),
                               match[:, 1].sum().float(), valid[:, 1].sum().float(),
                               valid.sum().float(), w.sum().float()])
    return objective, summary


def prepare(model, target, row, cuts):
    """One frozen teacher pass supplies the prefix features and all label distributions."""
    prefix, answer = row["prompt_ids"], row["completion_ids"]
    ids = torch.tensor(prefix + answer, device=next(model.parameters()).device)
    anchors, index, valid = positions(len(prefix), len(answer), cuts, model.c.slots, ids.device)
    with torch.no_grad():
        result = target.model(input_ids=ids[None, :], use_cache=False, output_hidden_states=True)
        features = [result.hidden_states[layer+1][0].detach() for layer in model.c.taps]
        hidden = result.last_hidden_state[0][index]
        del result
        teacher = target.get_output_embeddings()(hidden)
        predecessor = target.get_input_embeddings()(ids[index])
    memory = model.memory(features)
    prediction = model(memory, anchors, predecessor[:, 0])
    return prediction, predecessor, hidden, teacher, ids[index+1], valid


def distill(model, target, row, cuts, mode):
    prediction, previous, hidden, teacher, actual, valid = prepare(model, target, row, cuts)
    draft = target.get_output_embeddings()(prediction) + model.correction_for(previous, prediction)
    return loss_and_stats(prediction, draft, hidden, teacher, actual, valid, mode)


def backward_prefix(model, target, row, cuts, batch, chunk=64):
    """Accumulate vocabulary gradients with the same whole-reply loss as distill.

    Each chunk contains complete seven-token windows. The relative weight of a
    chunk depends on the first disagreement in each window and its valid tail.
    Weighting chunks by count alone would change the training objective.
    """
    if batch <= 0 or chunk <= 0:
        raise ValueError("Require positive batch and readout chunk sizes")
    head = target.get_output_embeddings()
    if any(p.requires_grad for p in head.parameters()):
        raise ValueError("Freeze Qwen before training the drafter")
    device = next(model.parameters()).device.type
    mixed = device == "cuda" or head.weight.dtype == torch.bfloat16
    with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
        pred, prev, hidden, teacher, actual, valid = prepare(model, target, row, cuts)
    mass = weights(teacher.argmax(-1), actual, valid, "prefix").sum()
    grad = torch.empty_like(pred)
    parts = []
    for i in range(0, len(cuts), chunk):
        s = slice(i, i + chunk)
        x = pred[s].detach().requires_grad_(True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
            draft = head(x) + model.correction_for(prev[s], x)
            loss, stats = loss_and_stats(x, draft, hidden[s], teacher[s], actual[s], valid[s])
        # Every start has at least its first valid label with weight 1.5.
        (loss * (stats[7] / mass) / batch).backward()
        grad[s] = x.grad
        stats[:2] *= stats[[7, 6]]
        parts.append(stats)
        del draft, x, loss
    pred.backward(grad)
    totals = torch.stack(parts).sum(0)
    totals[:2] /= totals[[7, 6]]
    return totals
