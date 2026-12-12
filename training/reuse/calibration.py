"""Measure what conditional draft scores can contribute after a tree rejects a branch.

This offline experiment uses the preceding draft grid, not hidden states from
Qwen. Lanes in two grids use different token orders. We carry statistics of
each distribution and never equate their lane numbers across rounds.
"""

from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import math

import torch
from torch.nn import functional as F
from ..candidate_retention import sha_file
from .best import reference
from .length_routes import table

FIXED = {"plain": 1.0, "flat": 1.5, "flat2": 2.0}
FITTED = ("current", "available", "reversed", "aligned")
RULES = (*FIXED, *FITTED)
PILOT = (
    "3a4c2fb816879658fbdd69c90f408929aebddc200c8e673f46b9e570f6483f8e",
    "5825b3f0db0e9aa138c2f12098a45dcc1c22b7c2907562ce9d98656f35bef274",
    "e8f37e090111bed200b442aae4b23d7fb1e99a027b19aabb4df3714b959baa47",
)


@dataclass
class Branches:
    # Edges leave the alternatives immediately following the last accepted row.
    # Keep all descendants of that row. Align positions relative to the correction.
    offset: torch.Tensor
    feature: torch.Tensor


def describe(x):
    logp = x.float().log_softmax(-1)
    p = logp.exp()
    first, second = p.topk(2, -1).values.unbind(-1)
    entropy = -(p * logp).sum(-1) / math.log(16)
    return torch.stack([first, first - second, entropy], -1) - 0.5


def follow(tree, row, truth, room):
    """Read no more labels than Qwen would have emitted."""
    parent = tree.parent[row].tolist()
    lane = tree.lane[row].tolist()
    edge = {(p, t): j for j, (p, t) in enumerate(zip(parent, lane), 1)}
    last = 0
    for h in range(len(truth)):
        if h + 1 >= room:
            return room, None
        child = edge.get((last, int(truth[h])))
        if child is None:
            return h + 1, last
        last = child
    return min(room, len(truth) + 1), None


def collect(tree, row, last, step, descriptors):
    """The rejected inputs occupy depths step and later in the last subtree."""
    depth = tree.depth[row]
    if last is None:
        return Branches(depth[:0], descriptors.new_empty((0, 3)))
    kept = (depth >= step) & (depth < len(descriptors))
    if last:
        kept &= tree.visible[row, :, last - 1]
    lane = tree.lane[row, kept]
    k = depth[kept]
    # A token at depth k determines the score row for depth k+1.
    return Branches(k - step, descriptors[k, lane])


def past(record, d, width, reverse=False):
    """[slot, old node, descriptor]. A fourth field marks a present node."""
    out = torch.zeros(d, width, 4)
    if record is not None and len(record.offset):
        k, feat = record.offset, record.feature
        at = k.max() - k if reverse else k
        j = torch.arange(len(k))
        out[at, j, :3] = feat
        out[at, j, 3] = 1.0
    return out


def labels(gold, room):
    """Include the first out-of-set outcome. Later transitions are unreachable."""
    y = gold[:room]
    no = (y < 0).nonzero()
    if len(no):
        y = y[: int(no[0]) + 1]
    return y


def setup(table):
    x, y = table["scores"], table["target"]
    if (
        x.ndim != 4
        or y.shape != x.shape[:2]
        or x.shape[-2:] != (16, 16)
        or len(x) == 0
        or x.size(1) not in (7, 11, 15)
        or y.dtype != torch.long
        or int(y.min()) < -1
        or int(y.max()) > 15
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid conditional table")
    return x.float(), y, describe(x)


def context(d):
    return torch.arange(d).float() / max(d - 1, 1) - 0.5


def train_rows(data, width):
    x, y, z = data
    d = x.size(1)
    pos = context(d)
    tree = reference(x.log_softmax(-1), width)
    parts = []
    for i in range(len(x)):
        step, last = follow(tree, i, y[i], len(x) - i)
        j = i + step
        if j == len(x):
            continue
        branch = collect(tree, i, last, step, z[i])
        gold = labels(y[j], len(x) - j)
        t = torch.arange(len(gold))
        prev = F.pad(gold[:-1], (1, 0))
        parts.append(
            (
                x[j, t, prev],
                z[j, t, prev],
                pos[t],
                past(branch, d, width)[t],
                past(branch, d, width, True)[t],
                gold,
            )
        )
    if not parts:
        raise ValueError("Missing nonterminal rounds")
    return tuple(torch.cat(v, 0) for v in zip(*parts))


class Calibrate(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in FITTED:
            raise ValueError(mode)
        self.mode = mode
        features = 5 if mode == "current" else 6 if mode == "available" else 9
        self.weights = torch.nn.Parameter(torch.zeros(features, 2))
        if mode in ("aligned", "reversed"):
            self.attend = torch.nn.Parameter(torch.zeros(3))

    def forward(self, current, pos, old):
        # Calibrate the relative scores and the mass outside the shortlist.
        cols = [torch.ones_like(pos)[..., None], pos[..., None], current]
        if self.mode != "current":
            seen = old[..., 3]
            cols.append(seen.amax(-1, keepdim=True))
            if self.mode != "available":
                feature = old[..., :3]
                link = (current[..., None, :] * feature * self.attend).sum(-1)
                weight = link.masked_fill(seen == 0, -1.0e6).softmax(-1) * seen
                cols.append((weight[..., None] * feature).sum(-2))
        scale, mass = (torch.cat(cols, -1) @ self.weights).unbind(-1)
        return scale.clamp(-1.6, 1.1).exp(), mass + math.log(19.0)


def fit(folds, mode):
    x, z, pos, real, reverse, y = [torch.cat(v, 0) for v in zip(*folds)]
    old = reverse if mode == "reversed" else real
    net = Calibrate(mode)
    opt = torch.optim.LBFGS(net.parameters(), max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        scale, mass = net(z, pos, old)
        is_in = y >= 0
        ranking = F.cross_entropy(x * scale[:, None], y, ignore_index=-1, reduction="sum") / len(y)
        coverage = F.binary_cross_entropy_with_logits(mass, is_in.float())
        penalty = sum(p.square().sum() for p in net.parameters())
        loss = ranking + coverage + 0.005 * penalty
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite calibration")
        loss.backward()
        return loss

    opt.step(closure)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Invalid fitted coefficients")
    return net.eval()


def policy(x, z, record, width, mode, net):
    d = len(x)
    if mode in FIXED:
        return (x / FIXED[mode]).log_softmax(-1)
    if net.mode != mode:
        raise ValueError("Mismatched policy")
    pos = context(d)[:, None].expand(d, 16)
    old = past(record, d, width, mode == "reversed")[:, None].expand(d, 16, width, 4)
    scale, mass = net(z, pos, old)
    return (x * scale[..., None]).log_softmax(-1) + F.logsigmoid(mass)[..., None]


@torch.inference_mode()
def replay(data, width, mode, net=None):
    x, y, z = data
    i = rounds = used = 0
    previous = None
    while i < len(x):
        logp = policy(x[i], z[i], previous, width, mode, net)
        tree = reference(logp[None], width)
        step, last = follow(tree, 0, y[i], len(x) - i)
        rounds += 1
        used += int(previous is not None and len(previous.offset) > 0)
        previous = collect(tree, 0, last, step, z[i])
        i += step
    return dict(mode=mode, nodes=width, rounds=rounds, available=used)


def opportunity(data, width):
    """Label-only scope of two filters at the next baseline miss.

    A discarded verifier row following the old last input can predict one
    more token. The old *draft* table has no such extra score at depth d.
    This accounting is separate from the arm used for fitting.
    """
    x, y, z = data
    tree = reference(x.log_softmax(-1), width)
    i = transitions = discarded = aligned = reunited = possible = 0
    while i < len(x):
        n, last = follow(tree, i, y[i], len(x) - i)
        j = i + n
        if j == len(x):
            break
        transitions += 1
        next_n, _ = follow(tree, j, y[j], len(x) - j)
        # A full block earns a bonus that lies outside this grid.
        # A terminal match requires no further correction.
        reachable = j + next_n < len(x) and next_n <= y.size(1) and int(y[j, next_n - 1]) >= 0
        possible += int(reachable)
        if last is not None:
            depths = tree.depth[i]
            sub = depths >= n
            if last:
                sub &= tree.visible[i, :, last - 1]
            discarded += int(sub.any())
            if reachable:
                depth = n + next_n - 1
                relevant = sub & (depths == depth)
                if relevant.any():
                    aligned += 1
                    previous = y[i, depth - 1]
                    if next_n == 1 and (tree.lane[i, relevant] == previous).any():
                        raise ValueError("The correction cannot be an offered child")
                    reunited += int((tree.lane[i, relevant] == previous).any())
        i = j
    return dict(
        transitions=transitions,
        discarded=discarded,
        available_miss=possible,
        aligned_miss=aligned,
        same_token_miss=reunited,
    )


def evaluate(samples, width, *, pilot=False):
    """Use entirely separate prompts to fit the calibration coefficients."""
    if len(samples) != (3 if pilot else 30) or width not in (15, 31):
        raise ValueError("Require a registered set of prompts and verification width")
    folds = [train_rows(s, width) for s in (samples if pilot else samples[:10])]
    for hold in range(3) if pilot else [None]:
        training = [v for j, v in enumerate(folds) if j != hold]
        models = {mode: fit(training, mode) for mode in FITTED}
        for i in [hold] if pilot else range(10, 30):
            sample = samples[i]
            info = opportunity(sample, width)
            for mode in RULES:
                result = replay(sample, width, mode, models.get(mode))
                if mode == "plain" and result["rounds"] != info["transitions"] + 1:
                    raise ValueError("Inconsistent baseline route")
                yield dict(
                    prompt=i + 1,
                    fit_prompts=len(training),
                    fit_slots=sum(len(v[-1]) for v in training),
                    **result,
                    **(info if mode == "plain" else {k: "" for k in info}),
                )


def source(folders, pilot):
    if pilot:
        if len(folders) != 1:
            raise ValueError("Use the first three saved grids from job 14371827")
        items = []
        for j, h in enumerate(PILOT):
            path = folders[0] / f"grid-{j:02d}.pt"
            if sha_file(path) != h:
                raise ValueError("Pilot scores changed")
            items.append(setup(torch.load(path, map_location="cpu", weights_only=True)))
        yield "dspine", 15, items
    else:
        from .adaptive import inputs

        arms = defaultdict(list)
        for model, d, p, t in inputs(folders):
            if p != len(arms[model, d]) + 1 or t["scores"].size(1) != d:
                raise ValueError("Invalid order or depth")
            arms[model, d].append(setup(t))
        if set(arms) != {("dspine", 15), ("dspark", 7), ("dspark", 11), ("dspark", 15)}:
            raise ValueError("Incomplete grids")
        for (model, d), items in arms.items():
            yield model, d, items


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for model, d, data in source(args.folders, args.pilot):
        for width in (15, 31):
            rows.extend(dict(model=model, depth=d, **v) for v in evaluate(data, width, pilot=args.pilot))
    if args.out:
        from ..candidate_retention import write_json
        import os

        args.out.mkdir(parents=True, exist_ok=False)
        out = args.out / "calibration.csv"
        out.write_text(table(rows))
        write_json(
            args.out / "study.json",
            dict(
                release=os.environ["REUSE_COMMIT"],
                torch=str(torch.__version__),
                pilot=args.pilot,
                sha256=sha_file(out),
            ),
        )
    else:
        print(table(rows), end="")
