"""Differentiate expected verification work under a one-token repair model.

At a nonterminal miss, supplying the correct next node adds one token to the
advance. All later decisions use the table at the prefix actually reached.
The controlled intervention uses the recorded answer at training time.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .best import reference
from .extension import visits
from .fork import progress_on_reference

REPAIRS = ("absent", "pruned")
KINDS = (*REPAIRS, "depth", "terminal")


@dataclass(frozen=True)
class Event:
    step: int
    kind: str


@dataclass(frozen=True)
class Evaluation:
    work: float
    reach: list
    future: list
    benefit: list


def classify(step, labels, remaining):
    """The last correction has no room for a second target token at the end."""
    if (type(step) is not int or type(remaining) is not int
            or not 1<=step<=min(len(labels)+1,remaining)
            or any(type(k) is not int or not -1<=k<16 for k in labels)
            or any(k<0 for k in labels[:step-1])):
        raise ValueError("Invalid advance or missing verified prefix")
    if step==remaining:
        return "terminal"
    if step>len(labels):
        return "depth"
    return "absent" if labels[step-1]==-1 else "pruned"


def boundaries(item, nodes=31):
    """Rebuild the highest-probability tree and locate the first uncovered edge."""
    if nodes not in (15,31):
        raise ValueError("Use a tree with 15 or 31 candidates")
    if not item.table:
        if item.limits["original"]:
            raise ValueError("Missing grid for an answer that needs verification")
        return []
    scores,target = item.table["scores"],item.table["target"]
    n,depth = target.shape
    if (not n or depth not in (7,31) or scores.shape!=(n,depth,16,16)
            or target.dtype!=torch.long or not torch.isfinite(scores).all()):
        raise ValueError("Invalid table geometry")
    tree = reference(scores.float().log_softmax(-1),nodes)
    steps = progress_on_reference(tree,target,torch.arange(n,0,-1)).tolist()
    if nodes==31 and len(visits(steps))!=item.limits["original"]:
        raise ArithmeticError("Different unmodified route")
    return [Event(s,classify(s,labels[:nodes],n-i))
            for i,(s,labels) in enumerate(zip(steps,target.tolist(),strict=True))]


def evaluate(events,probabilities,costs=None):
    """Return work and its negative partial derivatives with respect to repair rates.

    The probability of reaching i depends only on earlier decisions. Conditional on
    reaching it, a repair replaces the suffix at j=i+step by the suffix at j+1.
    For an independent change at one boundary the response is exactly affine.
    """
    n = len(events)
    costs = [1.]*n if costs is None else list(costs)
    if (len(costs)!=n or len(probabilities)!=n
            or any(not math.isfinite(x) or x<=0 for x in costs)):
        raise ValueError("Use one finite positive cost and one repair rate per prefix")
    future,reach,benefit = [0.]*(n+1),[0.]*(n+1),[0.]*n
    for i in reversed(range(n)):
        row,p = events[i],probabilities[i]
        j = i+row.step
        if (row.kind not in KINDS or type(row.step) is not int or not i<j<=n
                or (j==n)!=(row.kind=="terminal") or not 0<=p<=1
                or row.kind not in REPAIRS and p!=0):
            raise ValueError("Unsupported intervention or exit")
        tail = future[j]
        if row.kind in REPAIRS:
            tail = (1-p)*tail+p*future[j+1]
        future[i] = costs[i]+tail
    reach[0] = 1.
    for i,(row,p) in enumerate(zip(events,probabilities,strict=True)):
        j = i+row.step
        reach[j] += (1-p)*reach[i]
        if row.kind in REPAIRS:
            reach[j+1] += p*reach[i]
            benefit[i] = reach[i]*(future[j]-future[j+1])
    total = math.fsum(q*c for q,c in zip(reach[:-1],costs,strict=True))
    if not math.isclose(reach[n],1.,rel_tol=1e-10) or not math.isclose(total,future[0],abs_tol=1e-10):
        raise ArithmeticError("Inconsistent forward and backward work")
    return Evaluation(total,reach,future,benefit)


def repair(events,p,kinds=REPAIRS):
    if not 0<=p<=1 or not set(kinds)<=set(REPAIRS):
        raise ValueError("Unknown repair family or rate")
    return evaluate(events,[p if r.kind in kinds else 0. for r in events])


def minimum_work(events):
    """Minimum work when an oracle may refuse a harmful repair at any prefix."""
    v = [0]*(len(events)+1)
    for i in reversed(range(len(events))):
        row = events[i]
        j = i+row.step
        v[i] = 1+(min(v[j],v[j+1]) if row.kind in REPAIRS else v[j])
    return v[0]
