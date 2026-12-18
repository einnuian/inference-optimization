"""Run one request or a fixed group of four with a common arrival time."""
from __future__ import annotations

import time

import torch

from .packet_layout import LAYOUTS
from .paired_decode import start, verify_blocks
from .tree import audit_tree


def proposal(engine, request, width, routed):
    """Supply the anchor followed by the proposed tokens in the verifier's order."""
    i = request.cache.get_seq_length()
    draft = request.draft
    ids = request.buffer[:, i:i+1]
    tree = None
    if draft is not None:
        result, reused = draft.propose(request.buffer, i)
        guesses = result.ids
        cursor = draft.committed if hasattr(draft, "append_raw") else draft.cursor
        if reused or cursor != i or guesses.shape != (1, width-1):
            raise ValueError("Incomplete history or incorrect proposal shape")
        if routed:
            tree = draft.refiner.tree
            rewrite = getattr(draft, "rewrite_tree", None)
            if rewrite is not None:
                guesses, tree = rewrite(request.buffer[0, :i+1], guesses, tree)
        ids = torch.cat((ids, guesses), 1)
    if ids.shape != (1, width) or routed != (tree is not None):
        raise ValueError("Submission differs from the registered verification layout")
    bank = engine.banks[request.owner]
    parents = tree.parent if routed else bank.all_pos[:width-1][None]
    return engine.block(request.owner, ids, i, tree), parents


@torch.inference_mode()
def generate(engine, prompts, drafts, layout, cap, eos, *, audit=False, first=None, finished=None):
    """Prefill each prompt separately, then combine all active requests at every step."""
    n = len(prompts)
    width, routed = layout
    if (n not in (1, 4) or len(drafts) != n or len(engine.banks) < n or layout not in LAYOUTS
            or type(routed) is not bool or type(width) is not int
            or any((d is None) != (width == 1) for d in drafts)
            or width != 1 and len({id(d) for d in drafts}) != n):
        raise ValueError("Supply one or four requests and independent drafters of the declared shape")
    batch = []
    for i, (prompt, draft) in enumerate(zip(prompts, drafts, strict=True)):
        request = start(engine, i, prompt, draft, cap, eos, first=first)
        batch.append(request)
        if finished is not None and not request.active(cap, eos):
            finished(i)
    calls = 0
    while active := [q for q in batch if q.active(cap, eos)]:
        items = [proposal(engine, q, width, routed) for q in active]
        calls += verify_blocks(engine, active, items, cap, eos, True, audit, finished)
    if calls != max(len(q.steps) for q in batch):
        raise ArithmeticError("Each live request needs one verification per group step")
    for q in batch:
        if audit:
            audit_tree(q.steps, q.answer, eos, cap)
        if len(q.answer) != 1+sum(row[2] for row in q.steps):
            raise ArithmeticError("Committed tokens differ from the visible output")
    return [(q.answer, q.steps) for q in batch], calls


def measure(engine, prompts, drafts, layout, cap, eos, *, clock=time.perf_counter, sync=torch.cuda.synchronize):
    """Use one wall clock for the group, including prefill and the last host-visible token."""
    n = len(prompts)
    first, ready = [None]*n, [None]*n
    def record(values, i):
        if values[i] is not None:
            raise ValueError("Repeated host timestamp")
        values[i] = clock()-t0
    sync()
    t0 = clock()
    out, calls = generate(engine, prompts, drafts, layout, cap, eos,
                          first=lambda i: record(first, i), finished=lambda i: record(ready, i))
    sync()
    elapsed = clock()-t0
    if not all(0 < a <= b <= elapsed for a, b in zip(first, ready, strict=True)):
        raise ValueError("Invalid response clock")
    return dict(seconds=elapsed, first=first, ready=ready, calls=calls,
                ids=[a for a, _ in out], steps=[b for _, b in out])
