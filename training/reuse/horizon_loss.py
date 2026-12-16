"""Train two Compact horizons on the same Qwen pass and the same anchor tokens."""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .horizons import WIDTHS
from .supervision import loss_and_stats, positions, weights


@dataclass(frozen=True)
class Frame:
    features: tuple
    anchors: torch.Tensor
    hidden: torch.Tensor
    previous: torch.Tensor
    actual: torch.Tensor
    valid: torch.Tensor
    logits: torch.Tensor
    lookup: torch.Tensor
    winners: torch.Tensor


@torch.no_grad()
def frame(target, config, row, cuts):
    """Project each unique teacher state once, then gather its repeated labels."""
    prefix, answer = row["prompt_ids"], row["completion_ids"]
    head = target.get_output_embeddings()
    ids = torch.tensor(prefix + answer, device=head.weight.device)
    anchors, index, valid = positions(len(prefix), len(answer), cuts, config.slots, ids.device)
    result = target.model(input_ids=ids[None], use_cache=False, output_hidden_states=True)
    features = tuple(result.hidden_states[i+1][0] for i in config.taps)
    unique, mapping = torch.unique(index.reshape(-1), return_inverse=True)
    hidden = result.last_hidden_state[0][unique]
    del result
    previous = target.get_input_embeddings()(ids[unique])
    scores = head(hidden)
    if scores.shape != (len(unique), config.vocab):
        raise ValueError("Unexpected Qwen scores")
    return Frame(features, anchors, hidden, previous, ids[index+1], valid, scores,
                 mapping.view_as(index), scores.argmax(-1))


def backward(model, head, data, batch, chunk, *, mixed):
    """Keep the original per-reply loss, including the error-dependent weights."""
    n = model.c.slots
    ix = data.lookup[:, :n]
    actual = data.actual[:, :n]
    valid = data.valid[:, :n]
    w = weights(data.winners[ix], actual, valid, "prefix")
    mass = w.sum()
    device = data.anchors.device.type
    with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
        h = model.memory(data.features)
        pred = model(h, data.anchors, data.previous[ix[:, 0]])
    grad = torch.empty_like(pred)
    parts = []
    for start in range(0, len(ix), chunk):
        span = slice(start, start+chunk)
        query = pred[span].detach().requires_grad_(True)
        labels = ix[span]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
            draft = head(query)+model.correction_for(data.previous[labels], query)
            loss, stats = loss_and_stats(query, draft, data.hidden[labels], data.logits[labels],
                                         actual[span], valid[span])
        (loss*(stats[7]/mass)/batch).backward()
        grad[span] = query.grad
        stats[:2] *= stats[[7, 6]]
        parts.append(stats)
        del draft, loss, query
    pred.backward(grad)
    stats = torch.stack(parts).sum(0)
    stats[:2] /= stats[[7, 6]]
    return stats, w.sum(0)


def paired_backward(short, long, target, row, cuts, batch, chunk=16):
    """Accumulate one reply in each of two independent training graphs."""
    a, b = short.c, long.c
    if ((a.slots, b.slots) not in tuple(zip(WIDTHS, WIDTHS[1:])) or a != replace(b, slots=a.slots)
            or batch < 1 or chunk < 1 or len(set(cuts)) != len(cuts)
            or not hasattr(long, "slot_visibility") or any(p.requires_grad for p in target.parameters())):
        raise ValueError("Require nested horizons, distinct starts and a frozen target")
    head = target.get_output_embeddings()
    device = head.weight.device.type
    mixed = device == "cuda" or head.weight.dtype == torch.bfloat16
    with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
        data = frame(target, b, row, cuts)
    return tuple(backward(model, head, data, batch, chunk, mixed=mixed) for model in (short, long))
