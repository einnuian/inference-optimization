"""Audit the concentration of training weights and the actual parameter changes."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import math

import torch

from .recovery_loss import ARMS, RATE, assign
from .recovery_value import Event, REPAIRS, repair


def concentration(rows,slots):
    stats = []
    for row in rows:
        events = [Event(*e) for e in row["events"]]
        plan,counts = assign(events,slots)
        effects = repair(events,RATE)
        groups = Counter((e.kind,e.step) for i,e in enumerate(events)
                         if e.kind in REPAIRS and effects.reach[i]>0)
        weights = {k:dict(maximum=float(w.max()),effective=1./float(w.double().square().sum()))
                   for k,w in plan.items()}
        stats.append(dict(i=row["i"],weights=weights,positive_mass=math.fsum(
            max(0.,v) for v in effects.benefit),singletons=sum(n==1 for n in groups.values()),
            groups=len(groups),eligible=sum(groups.values()),changed=counts["changed"],
            fallback=counts["fallback"],negative=counts["negative"],
            reach_distance=counts["immediate_tv"],rotation_distance=counts["rotation_tv"]))
    return stats


@torch.no_grad()
def similarity(items):
    """Compare aligned parameter lists without flattening the entire model."""
    def dot(a,b):
        return float(torch.stack([(x*y).sum() for x,y in zip(a,b,strict=True)]).double().sum())
    lengths = {key:math.sqrt(dot(arr,arr)) for key,arr in items.items()}
    if any(not math.isfinite(v) for v in lengths.values()):
        raise ValueError("Nonfinite change")
    cos = {}
    for a,b in combinations(ARMS,2):
        denom = lengths[a]*lengths[b]
        cos[a+"_"+b] = dot(items[a],items[b])/denom if denom else None
    return dict(norm=lengths,cosine=cos)


@torch.no_grad()
def before(arms):
    grads = {k:[p.grad for p in net.parameters()] for k,net in arms.items()}
    saved = {k:[p.detach().clone() for p in net.parameters()] for k,net in arms.items()}
    return similarity(grads),saved


@torch.no_grad()
def after(arms,saved):
    for key,net in arms.items():
        for weight,prior in zip(net.parameters(),saved[key],strict=True):
            prior.neg_().add_(weight)
    return similarity(saved)
