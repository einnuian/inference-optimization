"""Time all candidates interleaved on a single card under the same verifier."""
from __future__ import annotations

import random
import torch

from .artifacts import digest
from .graphdraft import prepare
from .pilot import append, make, run_one


def segment_groups():
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("graph-7", "graph-11")),
        ("dflash-author", ("graph-15",)),
        ("dflash-deepspec", ("graph-7",)),
        ("xpress", ("graph-512", "graph-full")),
        ("dspine", ("graph-15", "graph-tree-chain", "graph-tree-double",
                    "graph-tree-double-shared", "graph-tree-double-segments",
                    "graph-tree-unit-segments", "graph-tree-repair-shared")),
    ]


def joint_groups():
    return [
        ("target", ("hf", "graph", "serial", "block-control")),
        ("dspark", ("fresh", "graph-7", "graph-11", "graph-15", "graph-open")),
        ("dflash-author", ("fresh", "graph-15")),
        ("dflash-deepspec", ("fresh", "graph-7")),
        ("xpress", ("fresh", "graph-512", "graph-full")),
        ("dspine", ("fresh", "graph-15", "graph-tree-chain", "graph-tree-unit",
                    "graph-tree-double")),
    ]


def order_for(methods, label, repeat):
    """Paired repeats put each method at complementary offsets in the request order."""
    names = list(methods)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate methods")
    random.Random(20261212+int(digest(label)[:8], 16)+repeat//2).shuffle(names)
    return names[::-1] if repeat % 2 else names


def register(methods, target, key, policies, model=None):
    recorded = prepare(model, key, policies, target)
    for p in policies:
        if (key, p) in methods:
            raise ValueError("Duplicate runtime")
        draft = recorded[p] if p in recorded else make(model, key, p, target)
        methods[key, p] = target, draft
    print("READY", key, policies, torch.cuda.memory_allocated(), flush=True)


def time_joint(args, methods, cases, warm, eos, timed, checks):
    """Retain the revisions and every graph across repeats. Count prefill on each call."""
    for (key, p), (target, draft) in methods.items():
        for label, prompt in warm:
            out = run_one(target, draft, p, prompt, min(40, args.cap), eos, True)
            append(checks, dict(key=key, policy=p, prompt=label, **out))
    torch.cuda.reset_peak_memory_stats()
    for repeat in range(args.repeats):
        panel = reversed(cases) if repeat % 2 else cases
        for i, (label, prompt) in enumerate(panel, 1):
            for j, (key, p) in enumerate(order_for(methods, label, repeat)):
                target, draft = methods[key, p]
                r = run_one(target, draft, p, prompt, args.cap, eos)
                append(timed, dict(key=key, policy=p, prompt=label, repeat=repeat, order=j,
                                   prompt_tokens=prompt.size(1), **r))
            print("PAIRED", repeat, i, "of", len(cases), flush=True)
    return dict(joint_peak_bytes=torch.cuda.max_memory_allocated(), interleaved=True)
