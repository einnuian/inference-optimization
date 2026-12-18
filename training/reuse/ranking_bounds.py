"""Bound the checks a new ranking could remove on recorded greedy answers."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .adaptive import inputs
from .best import reference
from .discount import RULES, rankings
from .extension import visits
from .fork import progress_on_reference
from .paired import export
from .wide import prefix_maps


def minimum(advances, *, allow_stop=False):
    """Fewest calls when the entire future trajectory is available for selection."""
    n = len(advances)
    if not n or not advances[0] or any(len(v) != len(advances[0]) for v in advances):
        raise ValueError("Provide all policies at each start")
    calls = [0]*(n+1)
    for i in range(n-1, -1, -1):
        choices = advances[i]
        if any(type(v) is not int or not 1 <= v <= n-i for v in choices):
            raise ValueError("Advance lies outside the answer")
        if allow_stop:
            choices = range(1, max(choices)+1)
        calls[i] = 1+min(calls[i+k] for k in choices)
    return calls[0]


def count(table, *, cap=128):
    """All offsets have frozen scores. Only the suffix analysis reads the full answer."""
    x, truth, chain = (table[k] for k in ("scores", "target", "chain"))
    n, depth = x.shape[:2]
    if (not 1 <= n < cap or len(chain) != n or truth.shape != (n, depth)
            or truth.min() < -1 or truth.max() > 15):
        raise ValueError("Incompatible target lanes or answer length")
    left = torch.arange(n, 0, -1)

    def advances(matches):
        return torch.minimum(left, 1+matches.long().cumprod(1).sum(1))

    scores = rankings(x)
    if advances(prefix_maps(x.argmax(-1)).squeeze(-1) == truth).tolist() != chain:
        raise ValueError("Greedy chain differs from the original run")
    possible = advances(truth >= 0)
    steps = {}
    for name, logp in scores.items():
        tree = reference(logp, 31)
        take = progress_on_reference(tree, truth, left)
        if (take > possible).any():
            raise ValueError("A path cannot advance past its first missing token plus correction")
        steps[name] = take.tolist()
    routes = {name: len(visits(v)) for name, v in steps.items()}
    both = list(zip(steps["original"], steps["half"], strict=True))
    four = list(zip(*(steps[k] for k in RULES), strict=True))
    upper = possible.tolist()
    out = dict(starts=n, chain=len(visits(chain)), **routes,
               stop_half=minimum(list(zip(steps["half"])), allow_stop=True),
               choose_two=minimum(both), choose_four=minimum(four),
               longest_shortlist=len(visits(upper)),
               choose_shortlist=minimum(list(zip(upper)), allow_stop=True),
               perfect_depth=(n+depth)//(depth+1))
    if not (out["perfect_depth"] <= out["choose_shortlist"]
            <= min(out["stop_half"], out["longest_shortlist"], out["choose_four"])
            and out["choose_four"] <= out["choose_two"] <= min(out["original"], out["half"])
            and out["choose_four"] <= min(routes.values()) and out["stop_half"] <= out["half"]):
        raise ValueError("Invalid ordering of lower bounds")
    return out


def study(folders):
    results, identities = [], {}
    for model, depth, prompt, table in inputs(folders):
        values = count(table)
        if values["starts"] != identities.setdefault(prompt, values["starts"]):
            raise ValueError("Answer lengths differ at the same prompt")
        results.append(dict(model=model, depth=depth, prompt=prompt, **values))
    expected = {(m, d, p) for m, d in (("dspine", 15), ("dspark", 7), ("dspark", 11),
                                      ("dspark", 15)) for p in range(1, 31)}
    if (len(results) != len(expected) or sum(identities.values()) != 3117 or
            {(row["model"], row["depth"], row["prompt"]) for row in results} != expected):
        raise ValueError("Incomplete set of saved answers")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(export(study(args.folders)), end="")
