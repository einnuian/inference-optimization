"""Match continued training exposure across the two Compact horizons."""
from __future__ import annotations

from collections import Counter
import math

import torch

from ..refresh_warmup import sample_cuts
from .artifacts import digest
from .horizon_loss import paired_backward
from .horizons import SEED, resize
from .supervision import selection
from .train import BATCH, describe

COUNT = 256
CHUNK = 16
MAX_LR = 4e-5
WARMUP = 16
SOURCES = {"matched-4608": 64, "plain-64": 64, "plain-512": 512, "read-64": 64,
           "adapter-64": 64, "read-512": 512, "adapter-512": 512}


def order(rows):
    indices = selection(rows, COUNT*BATCH, seed=SEED)
    if len(set(indices)) != COUNT*BATCH:
        raise ValueError("Require one distinct reply per training example")
    return indices


def schedule(step):
    if not 1 <= step <= COUNT:
        raise ValueError("Expected one of 256 matched updates")
    return MAX_LR*min(1., step/WARMUP)


def pair(base, device):
    if base.c.slots not in (7, 15) or any(
            p.dtype != torch.float32 or not p.requires_grad for p in base.parameters()):
        raise ValueError("Require an unrounded trainable parent")
    models = [resize(base, d).train().to(device) for d in (base.c.slots, base.c.slots+8)]
    optimizers = [torch.optim.AdamW(m.parameters(), lr=schedule(1), betas=(.9, .95), weight_decay=.01,
                                   fused=device == "cuda") for m in models]
    return models, optimizers


def minibatch(rows, indices, step, cap, widths):
    """Count all valid labels independently of the model's training mask."""
    schedule(step)
    if cap not in (64, 512) or len(indices) != COUNT*BATCH or tuple(widths) not in ((7, 15), (15, 23)):
        raise ValueError("Expected a complete training plan")
    examples, starts = [], []
    sums = Counter()
    for i in range((step-1)*BATCH, step*BATCH):
        row = rows[indices[i]]
        n = len(row["completion_ids"])
        cuts = sample_cuts(n, cap, SEED, i)
        starts.append((indices[i], cuts))
        examples.append((row, cuts))
        sums.update(replies=1, tokens=len(row["prompt_ids"])+n, anchors=len(cuts))
        for width in widths:
            sums[f"valid{width}"] += sum(min(width, n-c) for c in cuts)
    return examples, dict(**sums, starts=digest(starts))


def update(models, optimizers, teacher, examples, exposure, step, chunk=CHUNK):
    """Use separate optimizers and gradient clipping for each horizon."""
    if (len(examples) != BATCH or len(models) != 2 or len(optimizers) != 2 or
            sum(len(c) for _, c in examples) != exposure["anchors"]):
        raise ValueError("The two updates need one complete batch")
    lr = schedule(step)
    for m, opt in zip(models, optimizers, strict=True):
        m.train()
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
    outputs = [paired_backward(*models, teacher, row, cuts, BATCH, chunk) for row, cuts in examples]
    metrics = {}
    for m, parts in zip(models, zip(*outputs, strict=True), strict=True):
        n = m.c.slots
        stats, mass = zip(*parts, strict=True)
        v = torch.stack(stats).sum(0)
        v[:2] /= BATCH
        summary = describe(v)
        by_slot = torch.stack(mass)
        # Each reply contributes equal total weight to its own update.
        fractions = (by_slot/by_slot.sum(1, keepdim=True)).mean(0)
        position_norms = m.positions.grad.detach().float().norm(dim=1).tolist()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        if (not torch.isfinite(v).all() or not torch.isfinite(fractions).all() or
                summary["supervised"] != exposure[f"valid{n}"] or
                summary["first"][1] != exposure["anchors"] or not math.isfinite(float(norm))):
            raise ValueError("Invalid gradient or supervision counts")
        metrics[str(n)] = dict(**summary, norm=float(norm), position_norms=position_norms,
                               fractions=fractions.tolist(),
                               new_weight=float(fractions[models[0].c.slots:].sum()))
    if any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("The teacher received a gradient")
    for opt in optimizers:
        opt.step()
    return dict(step=step, lr=lr, exposure=exposure, metrics=metrics)
