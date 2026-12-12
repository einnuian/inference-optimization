"""Test one read of rejected Qwen states at fixed corrections on DSpark-11.

The incoming chain determines the correction starts once. All next-round trees
see the same corrected anchors. A local gain is not an end-to-end timing result.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, resolve, snapshot, source, target_model
from .best import reference
from .decode import decode_head
from .extension import counts, scores, visits
from .fork import progress_on_reference
from .grid import PASS_SHA, label, transfer_rows
from .mtp_tree import propose
from .offpath import rejected_states
from .paired import export
from .pilot import load_model
from .trajectory import TRACE_SHA, references

D = 11
K = 16
FIXED = {"plain": 1.0, "half": 0.5}
FITTED = {"current": 1, "position": 3, "committed": 4, "reverse_keys": 4, "rejected": 4}


@dataclass
class Signals:
    # All projections refer to the output vocabulary of the current draft.
    base: torch.Tensor
    similarity: torch.Tensor
    projected: torch.Tensor
    available: torch.Tensor


@dataclass
class Case:
    prompt: int
    start: int
    signals: Signals
    labels: torch.Tensor
    room: int


def project(query, states, weights):
    """A weighted sum of projected values equals projecting the attended hidden state."""
    n = len(states)
    if not 1 <= n <= D or query.shape != (D, states.size(-1)) or weights.shape != (D, K, states.size(-1)):
        raise ValueError("Use the fresh 11-slot queries and between 1 and 11 cached rows")
    keys = states.float()
    similarity = F.normalize(query.float(), dim=-1) @ F.normalize(keys, dim=-1).T
    # Restrict to the current 16 candidates. No other vocabulary rows enter the memory test.
    projections = keys @ weights.float().transpose(1, 2)
    return F.pad(similarity, (0, D - n)), F.pad(projections, (0, 0, 0, D - n))


def forks(chain, answer):
    """Follow the original chain, skipping terminal corrections and full matches."""
    if chain.shape != (len(answer) - 1, D):
        raise ValueError("Wrong number of starts")
    advances = counts(chain.tolist(), answer)
    for i in visits(advances):
        step = advances[i]
        j = i + step
        if j < len(chain) and step <= D:
            bad = chain[i, step - 1 :]
            if int(bad[0]) == answer[j]:
                raise ValueError("Expected a mismatch at the correction")
            yield j, bad


@torch.no_grad()
def collect(net, draft, prompt, answer, prompt_id):
    seq = torch.tensor([prompt + answer])
    starts = torch.arange(len(prompt), seq.size(1) - 1)
    out = net.model(input_ids=seq, output_hidden_states=True, use_cache=True)
    committed, cache = out.last_hidden_state[0], out.past_key_values
    features = torch.cat([out.hidden_states[i + 1] for i in draft.target_layer_ids], -1)
    base, queries = scores(draft, features, seq, starts, D, "stair", return_states=True)
    grid = propose(draft.markov_head, base, seq[0, starts], "recursive")
    chain = grid.chain()
    if not torch.equal(chain, decode_head(draft, base, seq[0, starts])):
        raise ValueError("Candidate table changed the incoming greedy chain")
    del out, features, base
    head = net.get_output_embeddings()
    if getattr(head, "bias", None) is not None:
        raise ValueError("Expected the Qwen output projection without bias")
    result = []
    for j, bad in forks(chain, answer):
        end = len(prompt) + j
        # Position end holds the correction. Neither bank sees Qwen after it.
        past = rejected_states(net, cache, end, bad, depth=D)
        n = min(len(past), end)
        banks = (committed[end - n : end].flip(0), past[:n])
        candidates = grid.candidates[j]
        weights = head.weight[candidates].float()
        similarities, projections = zip(*(project(queries[j], h, weights) for h in banks))
        signals = Signals(
            grid.scores[j].clone(),
            torch.stack(similarities),
            torch.stack(projections),
            torch.arange(D) < n,
        )
        target = label(candidates, answer[j + 1 :])
        result.append(Case(prompt_id, j, signals, target, len(answer) - j - 1))
    return result


def stack(records):
    if not records:
        raise ValueError("No eligible corrections")
    shapes = {"base": (D, K, K), "similarity": (2, D, D), "projected": (2, D, D, K), "available": (D,)}
    for r in records:
        if (
            any(getattr(r, k).shape != shape for k, shape in shapes.items())
            or r.available.dtype != torch.bool
        ):
            raise ValueError("Invalid memory tensor or mask")
    x = Signals(*(torch.stack([getattr(r, k) for r in records]) for k in shapes))
    valid = x.available
    if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Memory must contain a nonempty contiguous prefix")
    if any(not torch.isfinite(a).all() for a in [x.base, x.similarity, x.projected]):
        raise ValueError("Nonfinite state or transition")
    return x


def residual(x, mode, params):
    """Compare an offset-only kernel with content attention over the same value rows."""
    bank = 0 if mode == "committed" else 1
    sim = x.similarity[:, bank]
    if mode == "reverse_keys":
        # Keep the output values in order and pair each with the opposite valid key.
        col = x.available.sum(-1, keepdim=True) - 1 - torch.arange(D)
        sim = sim.gather(-1, col.clamp_min(0)[:, None, :].expand_as(sim))
    pos = torch.arange(D)
    distance = (pos[None, :] - pos[:, None]).abs()
    affinity = -F.softplus(params[2]) * distance
    if mode != "position":
        affinity = affinity + params[3] * 8 * sim
    weight = affinity.masked_fill(~x.available[:, None, :], -torch.inf).softmax(-1)
    return torch.einsum("nti,ntiv->ntv", weight, x.projected[:, bank])


def score(x, mode, params=None):
    """No target labels, correction lengths or remaining generation length are arguments."""
    if mode in FIXED:
        return FIXED[mode] * x.base
    if mode not in FITTED or params is None or params.shape != (FITTED[mode],):
        raise ValueError("Expected one fitted coefficient vector for this control")
    base = params[0].clamp(-2.0, 1.0).exp() * x.base
    if mode == "current":
        return base
    return base + params[1] * residual(x, mode, params)[:, :, None, :]


def labels(cases):
    y = torch.stack([r.labels for r in cases])
    room = torch.tensor([r.room for r in cases])
    if (
        y.shape != (len(cases), D)
        or y.min() < -1
        or y.max() >= K
        or room.min() < 1
        or not torch.all(y.masked_select(torch.arange(D)[None] >= room[:, None]) == -1)
    ):
        raise ValueError("Invalid reference lane or padding")
    return y, room


def fit(cases):
    """Learn only from reachable reference edges on the first ten prompts."""
    if not cases or any(not 1 <= r.prompt <= 10 for r in cases):
        raise ValueError("Keep evaluation prompts out of training")
    x = stack([r.signals for r in cases])
    y, _ = labels(cases)
    # A missing candidate cannot be reached through a different next edge.
    rows, step = (y >= 0).long().cumprod(-1).nonzero(as_tuple=True)
    if not len(rows):
        raise ValueError("No reachable training labels")
    prev = F.pad(y[:, :-1], (1, 0))[rows, step]
    answer = y[rows, step]
    learned = {}
    for mode, n in FITTED.items():
        params = torch.nn.Parameter(torch.zeros(n))
        opt = torch.optim.LBFGS([params], max_iter=45, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = score(x, mode, params)[rows, step, prev]
            loss = F.cross_entropy(logits, answer) + 0.001 * params.square().sum()
            if not torch.isfinite(loss):
                raise ValueError("Invalid calibration loss")
            loss.backward()
            return loss

        opt.step(closure)
        learned[mode] = params.detach().clone()
    return learned, len(rows)


@torch.no_grad()
def evaluate(cases, learned):
    """Count tokens returned at the original correction points. The next start never moves."""
    if not cases or any(not 11 <= r.prompt <= 30 for r in cases):
        raise ValueError("Measure on the twenty separate development prompts")
    if len({(r.prompt, r.start) for r in cases}) != len(cases):
        raise ValueError("Duplicate correction start")
    x = stack([r.signals for r in cases])
    y, room = labels(cases)
    prompt = torch.tensor([r.prompt for r in cases])
    modes = [*FIXED, *FITTED]
    for nodes in (15, 31):
        advances = {}
        for mode in modes:
            lp = score(x, mode, learned.get(mode)).log_softmax(-1)
            advances[mode] = progress_on_reference(reference(lp, nodes), y, room)
        for i in range(11, 31):
            mask = prompt == i
            for mode in modes:
                progress = advances[mode][mask]
                diff = progress - advances["position"][mask]
                yield dict(
                    prompt=i,
                    nodes=nodes,
                    rule=mode,
                    corrections=len(progress),
                    returned=int(progress.sum()),
                    wins_vs_position=int((diff > 0).sum()),
                    losses_vs_position=int((diff < 0).sum()),
                    gain_vs_position=int(diff.clamp_min(0).sum()),
                    cost_vs_position=int((-diff).clamp_min(0).sum()),
                )


def paired(records):
    """Resample two prompts within each benchmark. Retain every correction from each draw."""
    import numpy as np

    modes = [*FIXED, *FITTED]
    expected = {(n, rule, i) for n in (15, 31) for rule in modes for i in range(11, 31)}
    rows = {(r["nodes"], r["rule"], r["prompt"]): r for r in records}
    if set(rows) != expected or len(records) != len(expected):
        raise ValueError("Missing or duplicate paired measurements")
    counts = np.array([rows[15, "plain", i]["corrections"] for i in range(11, 31)])
    if counts.min() < 0 or counts.sum() == 0:
        raise ValueError("Need corrections from the development prompts")
    rng = np.random.default_rng(20261212)
    first = rng.binomial(2, 0.5, size=(10000, 10))
    weights = np.concatenate([first, 2 - first], axis=1)
    n = weights @ counts
    good = n > 0
    for nodes in [15, 31]:

        def take(mode):
            group = [rows[nodes, mode, i] for i in range(11, 31)]
            if any(
                r["corrections"] != c or not c <= r["returned"] <= c * (D + 1)
                for r, c in zip(group, counts, strict=True)
            ):
                raise ValueError("Changed correction count or impossible progress")
            return np.array([r["returned"] for r in group])

        actual = take("rejected")
        for mode in modes[:-1]:
            control = take(mode)
            delta = actual - control
            draws = (weights[good] @ delta) / n[good]
            lo, hi = np.quantile(draws, [0.025, 0.975])
            yield dict(
                nodes=nodes,
                control=mode,
                corrections=int(counts.sum()),
                rejected=int(actual.sum()),
                reference=int(control.sum()),
                prompts_better=int((delta > 0).sum()),
                prompts_worse=int((delta < 0).sum()),
                extra_tokens_per_correction=float(delta.sum() / counts.sum()),
                low=float(lo),
                high=float(hi),
                valid_draws=int(good.sum()),
            )


def main():
    p = argparse.ArgumentParser()
    for name in ("root", "transfer", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    path = snapshot(args.root)
    weights, revision = resolve(args.root, "dspark")
    net = target_model(path, device="cpu", disable_mmap=True)
    draft = load_model(weights, "dspark", device="cpu", disable_mmap=True)
    train = list(references(args.root, path, 128))
    test = list(transfer_rows(args.transfer, path))
    if len(train) != 10 or len(test) != 20 or len({tuple(p) for _, p, _ in train + test}) != 30:
        raise ValueError("Use both original prompt panels without overlap")

    def panel(rows, start):
        events = []
        for i, (_, prompt, answer) in enumerate(rows, start):
            batch = collect(net, draft, prompt, answer, i)
            print("CORRECTIONS", i, len(batch), flush=True)
            events.extend(batch)
        return events

    fitting = panel(train, 1)
    learned, n = fit(fitting)
    coefficients = {k: v.tolist() for k, v in learned.items()}
    write_json(args.out / "fit.json", dict(parameters=coefficients, events=len(fitting), labels=n))
    testing = panel(test, 11)
    records = list(evaluate(testing, learned))
    file = args.out / "memory.csv"
    file.write_text(export(records))
    summary = args.out / "paired.csv"
    summary.write_text(export(list(paired(records))))
    write_json(
        args.out / "study.json",
        dict(
            release=os.environ["REUSE_COMMIT"],
            target=TARGET,
            dspark=revision,
            panel=PANEL_SHA,
            fit=TRACE_SHA,
            evaluation=PASS_SHA,
            depth=D,
            test_events=len(testing),
            paired_sha256=sha_file(summary),
            fit_sha256=sha_file(args.out / "fit.json"),
            sha256=sha_file(file),
        ),
    )
    print("COMPLETE", len(testing), sha_file(file), flush=True)


if __name__ == "__main__":
    main()
