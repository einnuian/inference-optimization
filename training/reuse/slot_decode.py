"""Vary request concurrency at a fixed 64-row ceiling on one Qwen call."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .paired_decode import WIDE, start, verify_round
from .tree import audit_tree


@dataclass(frozen=True)
class Policy:
    slots: int
    draft: str | None
    decoder: str
    nodes: int
    elastic: bool = False


# Every wide policy computes the same ranking of 63 nodes for each request.
SHORT = "graph-tree-best-flex-shared"
POLICIES = {
    "serial4": Policy(4, None, "serial", 0),
    "chain4": Policy(4, "graph-15", "chain", 15),
    "tree4": Policy(4, SHORT, "short_tree", 15),
    "one63": Policy(1, WIDE, "expand", 63),
    "two31": Policy(2, WIDE, "expand", 31),
    "two15": Policy(2, WIDE, "expand", 15),
    "four15": Policy(4, WIDE, "expand", 15),
    "four_expand": Policy(4, WIDE, "expand", 15, True),
}


def allocation(policy, indices):
    """Use the oldest active request to break the three-way tie."""
    if not 1 <= len(indices) <= policy.slots or len(set(indices)) != len(indices):
        raise ValueError("Invalid active request set")
    if not policy.elastic:
        return [policy.nodes]*len(indices)
    if len(indices) == 3:
        oldest = min(indices)
        return [31 if i == oldest else 15 for i in indices]
    return [64//len(indices)-1]*len(indices)


@torch.inference_mode()
def generate(engine, prompts, drafts, name, cap, eos, *, audit=False, finished=None, group=None):
    policy = POLICIES[name]
    if group is not None and policy.draft != SHORT:
        raise ValueError("Grouped vocabulary output requires the 15-position tree")
    if (not prompts or len(engine.banks) < policy.slots or len(drafts) < policy.slots
            or policy.draft is None and any(d is not None for d in drafts)
            or policy.draft is not None and
            (any(d is None for d in drafts) or len({id(d) for d in drafts}) != len(drafts))):
        raise ValueError("A private bank and draft state are required for each slot")
    slots = {}
    results = [None]*len(prompts)
    cursor = calls = 0
    starts = []

    def release(owner):
        i, request = slots.pop(owner)
        if finished is not None:
            finished(i)
        results[i] = request.answer, request.steps

    while cursor < len(prompts) or slots:
        while cursor < len(prompts) and len(slots) < policy.slots:
            owner = next(k for k in range(policy.slots) if k not in slots)
            r = start(engine, owner, prompts[cursor], drafts[owner], cap, eos)
            slots[owner] = cursor, r
            starts.append([owner, calls])
            cursor += 1
            if not r.active(cap, eos):
                release(owner)
        if slots:
            active = [slots[k] for k in sorted(slots)]
            limits = None
            if policy.draft == WIDE:
                limits = allocation(policy, [i for i, _ in active])
            calls += verify_round(engine, [r for _, r in active], policy.decoder, cap, eos,
                                  True, audit, release, limits=limits, group=group)
    if audit:
        for ids, steps in results:
            audit_tree(steps, ids, eos, cap)
    return results, starts, calls


def check(results, starts, calls, name, cap, eos):
    """Reconstruct occupancy from per-answer traces without using the live slot state."""
    policy = POLICIES[name]
    if (not results or len(results) != len(starts) or type(calls) is not int
            or not 0 <= calls <= len(results)*(cap-1)):
        raise ValueError("Missing answers or invalid call count")
    free = [0]*policy.slots
    schedule = [[] for _ in range(calls)]
    for i, ((ids, steps), entry) in enumerate(zip(results, starts, strict=True)):
        owner = free.index(min(free))
        begin = free[owner]
        if (list(entry) != [owner, begin] or any(type(v) is not int for v in entry)
                or begin+len(steps) > calls or not 1 <= len(ids) <= cap
                or any(type(t) is not int or t < 0 for t in ids)
                or any(t in eos for t in ids[:-1]) or len(ids) < cap and ids[-1] not in eos):
            raise ValueError("Overlapping ownership, skipped waiting request or invalid answer")
        free[owner] += len(steps)
        n = 1
        for j, step in enumerate(steps):
            width, hits, advance, reused = step[:4]
            if (any(type(v) is not int for v in step[:4]) or reused or advance < 1
                    or not 0 <= hits <= min(31, width, advance) or advance-hits not in (0, 1)
                    or j+1 < len(steps) and hits == advance):
                raise ValueError("Invalid accepted path or missing correction")
            n += advance
            schedule[begin+j].append((i, width))
        if n != len(ids):
            raise ValueError("Advances do not reconstruct the response length")
    histogram = [0]*4
    rows = checks = 0
    for batch in schedule:
        if not 1 <= len(batch) <= policy.slots:
            raise ValueError("Empty call or too many active requests")
        # The outer loop visits requests in arrival order. Oldest is first here.
        widths = [w for _, w in batch]
        if policy.elastic:
            expected = {1: [63], 2: [31, 31], 3: [31, 15, 15], 4: [15]*4}[len(batch)]
        else:
            expected = [policy.nodes]*len(batch)
        used = sum(widths)+len(batch)
        if widths != expected or used > 64:
            raise ValueError("Changed row allocation or incorrect request priority")
        histogram[len(batch)-1] += 1
        rows += used
        checks += len(batch)
    return dict(calls=calls, checks=checks, rows=rows, occupancy=histogram,
                drafts=checks if policy.draft else 0)


def evidence(results, starts, calls, name, cap, eos):
    return dict(summary=check(results, starts, calls, name, cap, eos), starts=starts,
                steps=[[list(s[:4]) for s in seq] for _, seq in results])


def verify(ids, details, name, cap, eos):
    pairs = list(zip(ids, details["steps"], strict=True))
    values = evidence(pairs, details["starts"], details["summary"]["calls"], name, cap, eos)
    if values != details:
        raise ValueError("Inconsistent slot records")
    return values["summary"]
