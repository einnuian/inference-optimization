"""Test whether a prefix can identify edits that reduce later verification.

The predictor is an offline diagnostic. It is never timed as part of decoding.
The comparison between length and future value shares a fitted reach model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .extension import visits
from .leaf_actions import DROP, FEATURES, Effects, Offers, effects, offers
from .leaf_value import Move, suffix

POLICIES = ("fixed", "length", "depth", "shuffled", "future")
SEED = 20261216


@dataclass(frozen=True)
class Example:
    key: str
    candidates: Offers
    labels: Effects
    # Available space under the declared output limit is known before generation.
    cap: int = 128

    def eligible(self):
        n = len(self.candidates.x)
        if not 0 < n < self.cap:
            raise ValueError("The answer exceeds the registered cap")
        available = self.cap-1-torch.arange(n)
        return self.candidates.valid & (self.candidates.depth < available[:, None])


def example(key, table, cap=128, *, rule="original"):
    proposed = offers(table["scores"], rule=rule)
    return Example(key, proposed, effects(proposed, table["target"]), cap)


@dataclass(frozen=True)
class Regression:
    mean: torch.Tensor
    scale: torch.Tensor
    coef: torch.Tensor

    def output(self, x):
        return (x.double()-self.mean)/self.scale @ self.coef[1:]+self.coef[0]


def regress(x, y, weight, *, logistic):
    """Fit a ridge model with an unpenalized intercept and a fixed penalty."""
    if (x.ndim != 2 or not len(x) or x.shape[:1] != y.shape or weight.shape != y.shape
            or not torch.isfinite(x).all() or not torch.isfinite(y).all()
            or not torch.isfinite(weight).all() or (weight <= 0).any()
            or (logistic and not ((y == 0) | (y == 1)).all())):
        raise ValueError("Invalid training arrays")
    x, y, w = x.double(), y.double(), weight.double()
    w = w/w.sum()
    mean = w @ x
    scale = (w @ (x-mean).square()).sqrt().clamp_min(1e-6)
    z = F.pad((x-mean)/scale, (1, 0), value=1.)
    penalty = torch.eye(z.size(1), dtype=z.dtype)*(.0001 if logistic else .05)
    penalty[0, 0] = 0.
    if logistic:
        theta = z.new_zeros(z.size(1))
        theta[0] = torch.logit(w @ y, eps=1e-8)
        def loss(v):
            return w @ F.binary_cross_entropy_with_logits(z @ v, y, reduction="none") + .5*v @ penalty @ v
        for _ in range(30):
            prob = (z @ theta).sigmoid()
            grad = z.T @ (w*(prob-y))+penalty @ theta
            if grad.abs().max() < 1e-9:
                break
            hessian = z.T @ ((w*prob*(1-prob))[:, None]*z)+penalty
            step = torch.linalg.solve(hessian, grad)
            initial, alpha = loss(theta), 1.
            while loss(theta-alpha*step) > initial and alpha > 1e-6:
                alpha *= .5
            theta -= alpha*step
    else:
        theta = torch.linalg.solve(z.T @ (w[:, None]*z)+penalty, z.T @ (w*y))
    if not torch.isfinite(theta).all():
        raise ValueError("Nonfinite fit")
    return Regression(mean, scale, theta)


def permute(values, depth):
    """A negative control retains the measured distribution at each depth."""
    out = values.clone()
    gen = torch.Generator().manual_seed(SEED)
    for d in depth.unique():
        ix, = (depth == d).nonzero(as_tuple=True)
        out[ix] = values[ix[torch.randperm(len(ix), generator=gen)]]
    return out


@dataclass(frozen=True)
class Fit:
    training: frozenset
    reach: Regression
    future: Regression
    shuffled: Regression
    average: float
    depth: torch.Tensor
    count: int

    def predict(self, proposal, cap):
        n = len(proposal.x)
        remaining = cap-1-torch.arange(n)
        valid = proposal.valid & (proposal.depth < remaining[:, None])
        prob = self.reach.output(proposal.x).sigmoid().masked_fill(~valid, 0.)
        return dict(length=prob*self.average, depth=prob*self.depth[proposal.depth],
                    shuffled=prob*self.shuffled.output(proposal.x),
                    future=prob*self.future.output(proposal.x))


def fit(examples):
    """Weight each training conversation equally in the reach model."""
    features, matches, value, weights = [], [], [], []
    seen = set()
    for e in examples:
        if e.key in seen or not e.labels.unit_cost:
            raise ValueError("Repeated conversation or mixed units")
        seen.add(e.key)
        eligible = e.eligible()
        if eligible.any():
            features.append(e.candidates.x[eligible])
            matches.append(e.labels.hit[eligible])
            value.append(e.labels.value[eligible])
            weights.append(torch.full((len(features[-1]),), 1/len(features[-1]), dtype=torch.float64))
    if not features:
        raise ValueError("No supervised decisions")
    x, hit, y, w = map(torch.cat, (features, matches, value, weights))
    if not 0 < hit.sum() < len(hit):
        raise ValueError("Need both reachable and unreachable edges")
    reach = regress(x, hit, w, logistic=True)
    x, y, w = x[hit], y[hit], w[hit]
    depth = x[:, FEATURES.index("depth")].long()
    average = float((w @ y)/w.sum())
    if average <= 0:
        raise ValueError("A length gain lacks positive average value in this cohort")
    # Shrink each positional mean toward the pooled estimate by 16 observations.
    pooled = torch.full((33,), average, dtype=torch.float64)
    for d in depth.unique():
        mask = depth == d
        local = w[mask]
        pooled[d] = ((local @ y[mask])/local.mean()+16*average)/(int(mask.sum())+16)
    return Fit(frozenset(seen), reach, regress(x, y, w, logistic=False),
               regress(x, permute(y, depth), w, logistic=False), average, pooled, len(y))


def select(proposal, scores):
    """Choose one positive predicted gain or leave this prefix unchanged."""
    if scores.shape != proposal.valid.shape or not torch.isfinite(scores).all():
        raise ValueError("Invalid edge estimates")
    predicted = scores[:, None, DROP:]-scores[:, :DROP, None]
    feasible = proposal.feasible()
    best, which = predicted.masked_fill(~feasible, -torch.inf).flatten(1).max(1)
    return torch.where(best > 1e-9, which, -1), predicted


def evaluate(e, trained, *, attribution=False):
    if e.key in trained.training or not e.labels.unit_cost:
        raise ValueError("Evaluation trajectory is in training or uses different cost units")
    y, z = e.labels, e.candidates
    steps, actual = y.swaps(z)
    valid = z.feasible()
    options = steps.flatten(1)
    base = y.advance
    moves = [Move(b, hi, lo) for b, hi, lo in zip(base.tolist(), (options > base[:, None]).any(1).tolist(),
              ((options < base[:, None]) & (options > 0)).any(1).tolist(), strict=True)]
    longest = suffix(moves, strategy="longest")[0]
    oracle = suffix(moves, strategy="oracle")[0]
    original = visits(base.tolist())
    if len(original) != y.tails[0]:
        raise ValueError("Call count mismatch")
    predictions = trained.predict(z, e.cap)
    idx = torch.arange(len(base))
    for name in POLICIES:
        if name == "fixed":
            which, pred = idx.new_full(idx.shape, -1), torch.zeros_like(actual)
        else:
            which, pred = select(z, predictions[name])
        use = which >= 0
        pick = which.clamp_min(0)
        new = torch.where(use, options[idx, pick], base)
        delta = torch.where(use, actual.flatten(1)[idx, pick], 0.)
        route = visits(new.tolist())
        if not oracle <= len(route) or not torch.isfinite(delta).all():
            raise ValueError("Infeasible edit")
        # Each realized saving is V_base(i) - 1 - V_base(next). On the edited
        # route adjacent terms cancel and V_base(terminal) is zero.
        realized = delta[route]
        if realized.sum() != len(original)-len(route):
            raise ValueError("Edited-route savings do not reproduce the total call change")
        attribution_fields = {}
        if attribution:
            attribution_fields = dict(beneficial=int((realized > 0).sum()),
                                      harmful=int((realized < 0).sum()),
                                      saved_calls=int(realized.clamp_min(0).sum()),
                                      extra_calls=int((-realized).clamp_min(0).sum()))
        # Mean square error gives each original prefix the same weight.
        mse = (pred-actual).square().masked_fill(~valid, 0.).sum((1, 2))/valid.sum((1, 2))
        yield dict(prompt=e.key, policy=name, starts=len(base), baseline=len(original),
                   longest=longest, oracle=oracle, calls=len(route), edits=int(use[route].sum()),
                   altered=int((new[route] != base[route]).sum()), saved=int((delta[original] > 0).sum()),
                   harmed=int((delta[original] < 0).sum()), mse=float(mse[original].mean()),
                   fit_hits=trained.count, training=len(trained.training), **attribution_fields)


def crossfit(tables):
    """Hold out each source with its three prompts, fitting each model separately."""
    if set(tables) != set(range(1, 31)):
        raise ValueError("Expected three prompts per development source")
    for source in range(10):
        test = set(range(source+1, 31, 10))
        trained = fit([tables[j] for j in sorted(tables) if j not in test])
        for j in sorted(test):
            for record in evaluate(tables[j], trained):
                yield dict(source=source, **record)


def main():
    import argparse
    from collections import defaultdict
    from pathlib import Path
    from .adaptive import inputs
    from .discount import RULES
    from .paired import export
    from .ranking_bounds import count

    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs=4, type=Path)
    p.add_argument("--all-rankings", action="store_true")
    args = p.parse_args()
    rules = RULES if args.all_rankings else ("original",)
    versions = defaultdict(dict)
    for model, depth, index, table in inputs(args.folders):
        baseline = count(table) if args.all_rankings else {}
        for rule in rules:
            cohort = versions[model, depth, rule]
            if index in cohort:
                raise ValueError("Repeated development prompt")
            ex = example(str(index), table, rule=rule)
            if baseline and ex.labels.tails[0] != baseline[rule]:
                raise ValueError("The edit policy started from a different tree")
            cohort[index] = ex
    if len(versions) != 4*len(rules):
        raise ValueError("Incomplete development grids")
    rows = []
    for (model, depth, rule), examples in sorted(versions.items()):
        meta = dict(model=model, depth=depth)
        if args.all_rankings:
            meta["ranking"] = rule
        rows.extend(dict(**meta, **r) for r in crossfit(examples))
    print(export(rows), end="")


if __name__ == "__main__":
    main()
