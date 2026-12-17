"""Learn at more positions while limiting the extra vocabulary projections.

One Qwen pass supplies all three students. Their primary objective always
sees the full vocabulary at the same starts. The two auxiliary objectives
share a target-defined class set and an identical number of complete windows.
The candidate IDs enter only the training loss.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..refresh_warmup import sample_cuts
from .compact import Compact, Config, rms
from .supervision import loss_and_stats, positions

RULES = ("original", "repeat", "new")
PRIMARY = 64
MAXIMUM = 512
SLOTS = 7


@dataclass(frozen=True)
class Plan:
    primary: tuple
    repeat: tuple
    new: tuple

    @property
    def multiplier(self):
        return min(1., len(self.new)/len(self.primary))


def plan(length, cursor):
    if type(length) is not int or type(cursor) is not int or length < 1 or cursor < 0:
        raise ValueError("Require a positive completion length and a valid training cursor")
    cuts = sample_cuts(length, MAXIMUM, 42, cursor)
    primary = tuple(cuts[:PRIMARY])
    eligible = tuple(i for i in primary if i+SLOTS <= length)
    extra = tuple(i for i in cuts[PRIMARY:] if i+SLOTS <= length)
    if extra and not eligible:
        raise ValueError("No complete primary windows to repeat")
    control = tuple(eligible[j % len(eligible)] for j in range(len(extra)))
    return Plan(primary, control, extra)


def coverage(starts, length):
    return len({i for j in starts for i in range(j, min(j+SLOTS, length))})


def support(logits):
    """The two largest entries per row, with ties broken by lower vocabulary ID."""
    if logits.ndim != 2 or logits.size(0) < 1 or logits.size(1) < 2:
        raise ValueError("Expected nonempty vocabulary rows")
    first = logits.argmax(1, keepdim=True)
    second = logits.scatter(1, first, float("-inf")).argmax(1, keepdim=True)
    return torch.unique(torch.cat((first, second), 1), sorted=True)


@dataclass
class Window:
    anchors: torch.Tensor
    previous: torch.Tensor
    hidden: torch.Tensor
    actual: torch.Tensor
    valid: torch.Tensor
    teacher: torch.Tensor


@dataclass
class Reply:
    features: tuple
    plan: Plan
    ids: torch.Tensor | None
    full: Window
    extra: dict
    distinct: int


@torch.no_grad()
def read_reply(target, row, cursor, config=Config()):
    """Compute frozen features once, preserving the original 64-start teacher call."""
    if config.slots != SLOTS:
        raise ValueError("Use the registered seven-position student")
    head = target.get_output_embeddings()
    if head.weight.requires_grad or head.bias is not None:
        raise ValueError("Require a frozen bias-free Qwen readout")
    p, a = row["prompt_ids"], row["completion_ids"]
    draws = plan(len(a), cursor)
    tokens = torch.tensor(p+a, device=head.weight.device, dtype=torch.long)
    where = lambda cuts: positions(len(p), len(a), cuts, SLOTS, tokens.device)
    anchor, index, valid = where(draws.primary)
    out = target.model(input_ids=tokens[None], use_cache=False, output_hidden_states=True)
    features = tuple(out.hidden_states[t+1][0] for t in config.taps)
    hidden = out.last_hidden_state[0]
    del out
    lookup = target.get_input_embeddings()

    def window(start, slots, mask, scores):
        return Window(start, lookup(tokens[slots]), hidden[slots], tokens[slots+1], mask, scores)

    full = window(anchor, index, valid, head(hidden[index]))
    if not draws.new:
        return Reply(features, draws, None, full, {}, 0)

    # Both variants see the same support, including alternatives from new positions.
    # Compute teacher projections once per distinct position on the auxiliary rows.
    indices = [where(cuts) for cuts in (draws.repeat, draws.new)]
    all_positions = torch.stack([x[1] for x in indices])
    distinct, inverse = torch.unique(all_positions, sorted=True, return_inverse=True)
    scores = head(hidden[distinct])
    ids = support(scores)
    selected = scores.index_select(1, ids)
    if not torch.equal(ids[selected.argmax(1)], scores.argmax(1)):
        raise ValueError("Conditional teacher lost a greedy winner")
    del scores
    extra = {rule: window(*parts, selected[pos])
             for rule, parts, pos in zip(RULES[1:], indices, inverse, strict=True)}
    return Reply(features, draws, ids, full, extra, distinct.numel())


def restricted(model, head, prediction, previous, ids):
    """Gather the output rows first. The transition still receives the true predecessor."""
    if type(model) is not Compact or ids.ndim != 1 or ids.numel() < 2:
        raise ValueError("Use the unmodified Compact model and at least two output IDs")
    z = rms(model.bias_in(rms(previous)))
    return (F.linear(prediction, head.weight.index_select(0, ids)) +
            F.linear(z, model.bias_out.weight.index_select(0, ids)))


def conditional(scores, logits, prediction, hidden):
    """Forward KL, greedy cross-entropy and hidden cosine error on an entire window."""
    p = F.log_softmax(scores.float(), -1)
    q = F.log_softmax(logits.float(), -1)
    kl = (p.exp()*(p-q)).sum(-1)
    hard = -q.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
    distance = 1-F.cosine_similarity(prediction.float(), hidden.float(), dim=-1)
    return (.75*kl+.25*hard+.25*distance).mean()


def objective(model, head, reply, rule):
    if rule not in RULES:
        raise ValueError("Unknown auxiliary arm")
    memory = model.memory(reply.features)

    def state(w):
        return model(memory, w.anchors, w.previous[:, 0])

    w = reply.full
    h = state(w)
    scores = head(h)+model.correction_for(w.previous, h)
    main, stats = loss_and_stats(h, scores, w.hidden, w.teacher, w.actual, w.valid)
    if rule == "original" or reply.ids is None:
        return main, stats, main.new_zeros(())
    aux = reply.extra[rule]
    z = state(aux)
    extra = conditional(aux.teacher, restricted(model, head, z, aux.previous, reply.ids), z, aux.hidden)
    weight = reply.plan.multiplier
    return (main+weight*extra)/(1+weight), stats, extra.detach()
