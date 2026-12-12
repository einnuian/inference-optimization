"""Measure the reference learning rates and the reach of a 4,096-token cutoff."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import runpy

import torch

from ..candidate_retention import sha_file
from .paired import load
from .length_routes import table
from .selection import FEATURES

OPT = "ea75383106d5aba2412461fa800e1aa2ec19199499e31d5b9204744bf05cce3e"
RECIPE = "d784afd88119f4228177be71e45a5e80c069a0eec7ab6077f89c99aff444ec84"
LIMIT = 4096


def bucket(start, recorded, limit=LIMIT):
    """start indexes the preceding token from zero. Labels run from start+1 through start+n."""
    if type(start) is not int or start < 0 or not 1 <= recorded <= 7 or limit <= 0:
        raise ValueError("Expected a valid anchor and up to seven labels")
    if start + recorded < limit:
        return "within"
    return "across" if start + 1 < limit else "beyond"


def windows(panel, *replays):
    if sha_file(panel / "complete.json") != FEATURES:
        raise ValueError("Use the pinned Qwen validation panel")
    rows = load([panel, *replays])
    for part, n in (("selection", 128), ("additional", 256)):
        sample = [r for r in rows if r["panel"] == part]
        if len(sample) != n:
            raise ValueError("Incomplete common validation panel")
        for label in ("within", "across", "beyond"):
            subset = [r for r in sample if bucket(r["start"], r["recorded"]) == label]
            for name in sorted(sample[0]["models"]):
                yield dict(
                    panel=part,
                    span=label,
                    windows=len(subset),
                    slots=sum(r["length"] for r in subset),
                    model=name,
                    matches=sum(r["models"][name]["hits"] for r in subset),
                )


def trace(optimizer, steps):
    """Exercise the unmodified optimizer, including its own checkpoint format."""

    def create():
        model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        return model, optimizer(model, lr=0.0006, total_steps=steps, warmup_ratio=0.04, weight_decay=0.0)

    def run(model, opt, length):
        values = []
        for _ in range(length):
            values.append(opt.get_learning_rate())
            model.weight.grad = torch.ones_like(model.weight)
            opt.step()
        return values

    if steps < 25:
        raise ValueError("At least one warmup step required for the comparison")
    torch.manual_seed(42)
    model, opt = create()
    rates = run(model, opt, steps // 2)
    state = deepcopy(opt.state_dict())
    tail = run(model, opt, steps - len(rates))
    other, restored = create()
    restored.load_state_dict(state)
    if run(other, restored, len(tail)) != tail or not torch.equal(other.weight, model.weight):
        raise ValueError("Reference schedule changed on restart")
    torch.testing.assert_close(opt.fp32_params, restored.fp32_params, atol=0, rtol=0)
    return rates + tail


def reference(repo):
    path = repo / "deepspec/utils/optim.py"
    if sha_file(path) != OPT or sha_file(repo / "config/dspark/dspark_qwen3_8b.py") != RECIPE:
        raise ValueError("Use DeepSpec at 005e03b with its original optimizer and Qwen3-8B configuration")
    optimizer = runpy.run_path(str(path))["BF16Optimizer"]
    for dataset, n, epochs in [
        ("local", 18618, 1),
        ("local", 18618, 2),
        ("local", 18618, 10),
        ("illustration", 1300000, 10),
    ]:
        steps = n // 512 * epochs
        rates = trace(optimizer, steps)
        yield dict(
            dataset=dataset,
            examples=n,
            batch=512,
            passes=epochs,
            updates=steps,
            warmup=int(0.04 * steps),
            first=rates[0],
            second=rates[1],
            third=rates[2],
            peak_at=rates.index(max(rates)) + 1,
            maximum=max(rates),
            final=rates[-1],
            restart_equal=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--panel", type=Path, nargs="+")
    group.add_argument("--deepspec", type=Path)
    args = parser.parse_args()
    rows = windows(*args.panel) if args.panel else reference(args.deepspec)
    print(table(list(rows)), end="")
