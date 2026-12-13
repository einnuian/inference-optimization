"""Group the vocabulary multiplication across private 15-position DSpine drafts."""
from __future__ import annotations

import torch


def project(states, head, *, shared, fixed):
    """Compare identical projection kernels with one through four independent requests."""
    if not 1 <= len(states) <= 4 or any(
            h.shape != (1, 16, head.weight.shape[1]) or h.dtype != head.weight.dtype
            or h.device != head.weight.device for h in states):
        raise ValueError("Require one to four aligned 15-position drafts")
    if head.training or head.bias is not None or head.weight.requires_grad:
        raise ValueError("Expected a frozen Qwen vocabulary matrix")
    if fixed:
        from .matmul import linear

        def transform(x):
            return linear(x, head)
    else:
        transform = head
    inputs = [s[0, 1:] for s in states]
    if not shared or len(inputs) == 1:
        return tuple(transform(x) for x in inputs)
    # The anchor row has no proposal. Removing it before concatenation keeps
    # four independent vocabularies within the 64-row projection limit.
    return transform(torch.cat(inputs, dim=0)).split(15, dim=0)


def paired(drafts, *, shared, fixed):
    """Run each private backbone, project its predictions, then rank each tree privately."""
    if (not 1 <= len(drafts) <= 4 or len(set(map(id, drafts))) != len(drafts)
            or len({id(d.refiner) for d in drafts}) != len(drafts)
            or any(d.key != "dspine" or d.width != 16 or d.short is not None
                   or d.model is not drafts[0].model or d.head is not drafts[0].head
                   or d.policy != "graph-tree-best-flex-shared" for d in drafts)):
        raise ValueError("Use private trees and shared weights at the same depth")
    states, stashes = zip(*(d.hidden() for d in drafts), strict=True)
    scores = project(states, drafts[0].head, shared=shared, fixed=fixed)
    return tuple(d.refiner.select(s, z, d.noise)
                 for d, s, z in zip(drafts, scores, stashes, strict=True))
