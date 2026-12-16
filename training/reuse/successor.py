"""Does a candidate's next transition table help predict its own correctness?

All scoring features are functions of one frozen draft. Only the loss and
offline replay read Qwen's answers. Candidate IDs stay out of the fit.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .calibration import describe
from .wide import prefix_maps

MODES = ("current", "rotated", "aligned")
SHIFTS = {"augmented": 0, "shift_1": 1, "shift_5": 5, "shift_8": 8, "shift_13": 13}
SPECIFICITY = (*MODES, "shape", *SHIFTS)
PENALTY = .001


@dataclass(frozen=True)
class Rows:
    scores: torch.Tensor
    current: torch.Tensor
    chain: torch.Tensor
    successor: torch.Tensor


def inputs(scores):
    """Expose 16 candidate-specific continuations at every nonfinal slot."""
    if (scores.ndim != 4 or not len(scores) or scores.shape[-2:] != (16, 16)
            or scores.size(1) not in (7, 15, 31) or not torch.isfinite(scores).all()):
        raise ValueError("Expected a finite first-order grid")
    x = scores.float()
    n, d = x.shape[:2]
    # Include the current greedy path as a nuisance feature. Its previous token
    # can affect which candidates entered the next shortlist in Compact.
    greedy = prefix_maps(x.argmax(-1)).squeeze(-1)
    chain = F.one_hot(greedy, 16).float()
    z = describe(x)
    step = torch.arange(d, device=x.device).float()/(d-1)-.5
    same = torch.ones_like(z[..., :1])
    current = torch.cat((same, same*step[None, :, None, None], z), -1)
    # Row k at slot j+1 describes the consequences of selecting k at slot j.
    p = x[:, 1:].softmax(-1)
    certainty = p.amax(-1)
    agreement = 1-.5*(p-p.mean(-2, keepdim=True)).abs().sum(-1)
    f = torch.stack((certainty, agreement), -1)
    f = f-f.mean(-2, keepdim=True)
    f = torch.cat((f, f.new_zeros((n, 1, 16, 2))), 1)
    return Rows(x-x.amax(-1, keepdim=True), current, chain, f)


def observations(data, labels):
    """Use only reachable rows, up to and including the first missing candidate."""
    n, d = data.scores.shape[:2]
    if (labels.shape != (n, d) or labels.dtype != torch.long
            or labels.min() < -1 or labels.max() >= 16):
        raise ValueError("Invalid target lanes")
    reachable = F.pad((labels[:, :-1] >= 0).long().cumprod(1), (1, 0), value=1).bool()
    inside = torch.arange(d)[None, :] < torch.arange(n, 0, -1)[:, None]
    # The final target token ends the response. Include it in likelihood even
    # though its prediction cannot save another verifier call.
    i, j = (reachable & inside).nonzero(as_tuple=True)
    prev = F.pad(labels[:, :-1], (1, 0))[i, j]
    return (Rows(data.scores[i, j, prev], data.current[i, j, prev],
                 data.chain[i, j], data.successor[i, j]), labels[i, j])


def shape_features(scores):
    """Use the current candidate probability and log rank, giving tied lanes equal rank."""
    better = (scores.unsqueeze(-2) > scores.unsqueeze(-1)).sum(-1)
    rank = better.to(scores.dtype).log1p()/math.log(16)
    return torch.stack((scores.softmax(-1), rank), -1)


def width(mode):
    if mode not in SPECIFICITY:
        raise ValueError("Unknown successor treatment")
    return 6 if mode == "current" else 10 if mode in SHIFTS else 8


def conditional(row, mode, weights, *, shape=None):
    """Calibrate scale and greedy-chain preference with optional next-row terms."""
    if weights.shape != (width(mode),):
        raise ValueError("Wrong model or coefficient vector")
    scale = torch.exp((row.current @ weights[:5]).clamp(-2, 2))
    y = row.scores*scale.unsqueeze(-1)
    b = weights[5]*row.chain
    if mode in ("aligned", "rotated") or mode in SHIFTS:
        extra = row.successor @ weights[-2:]
        shift = SHIFTS.get(mode, 8 if mode == "rotated" else 0)
        b = b+(extra.roll(shift, -1) if shift else extra)
    if y.ndim == 4:
        b = b.unsqueeze(-2)
    if mode == "shape" or mode in SHIFTS:
        local = shape_features(row.scores) if shape is None else shape
        b = b+local @ weights[6:8]
    return (y+b).log_softmax(-1)


@dataclass(frozen=True)
class Model:
    mass: torch.Tensor
    coefficients: dict
    population: int
    present: int

    def apply(self, rows, mode):
        score = conditional(rows, mode, self.coefficients[mode])
        support = F.logsigmoid(rows.current @ self.mass)
        result = score+support.unsqueeze(-1)
        if not torch.isfinite(result).all() or result.max() > 0:
            raise ValueError("Invalid cumulative score for prefix search")
        return result


def optimize(k, loss):
    w = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    method = torch.optim.LBFGS([w], max_iter=60, tolerance_grad=1e-7, tolerance_change=1e-11,
                               line_search_fn="strong_wolfe")
    def closure():
        method.zero_grad()
        objective = loss(w)+PENALTY*w.square().sum()
        if not torch.isfinite(objective):
            raise ValueError("Invalid likelihood")
        objective.backward()
        return objective
    method.step(closure)
    closure()
    if not math.isfinite(w.grad.norm().item()) or w.grad.abs().max() > 2e-4:
        raise ValueError("Unstable calibration fit")
    return w.detach().float()


def fit(samples, modes=MODES):
    if not samples:
        raise ValueError("Empty training split")
    rows, targets = zip(*samples)
    labels = torch.cat(targets)
    found = labels >= 0
    if found.all() or not found.any():
        raise ValueError("Both included and missing targets are required")
    x = Rows(*(torch.cat([getattr(row, name) for row in rows]).double() for name in Rows.__annotations__))
    mass = optimize(5, lambda w: F.binary_cross_entropy_with_logits(x.current @ w, found.double()))
    coeff = {}
    shape = shape_features(x.scores) if any(k not in MODES for k in modes) else None
    for name in modes:
        def nll(w):
            pred = conditional(x, name, w, shape=shape)
            return F.nll_loss(pred, labels, ignore_index=-1, reduction="sum")/len(labels)
        coeff[name] = optimize(width(name), nll)
    return Model(mass, coeff, len(labels), int(found.sum()))
