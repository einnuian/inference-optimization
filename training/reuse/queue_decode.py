"""Time one arrival wave, refilling the four private cache slots in request order."""
from __future__ import annotations

import time

import torch

from .packet_decode import proposal
from .paired_decode import start, verify_blocks
from .tree import audit_tree
from .width_switch import options

SERIAL = (1, 1, 1, 1)
CHAIN = (32, 32, 32, 32)
MODES = ("serial", "chain", "tree")


def check_shape(mode, widths):
    if (mode not in MODES or type(widths) not in (list,tuple) or len(widths)!=4
            or any(type(x) is not int for x in widths)
            or mode == "tree" and any(w not in options(i) for i,w in enumerate(widths,1))
            or mode == "chain" and tuple(widths)!=CHAIN
            or mode == "serial" and tuple(widths)!=SERIAL):
        raise ValueError("Unexpected verification policy")


def step(engine, active, width, mode, cap, eos, audit, finished, *, group=None):
    if group is None:
        if mode == "tree":
            for q in active:
                q.draft.width = width
        items = [proposal(engine, q, width, mode=="tree") for q in active]
    else:
        items = []
        for q, prepared in zip(active, group(active), strict=True):
            if prepared is None:
                raise ValueError("Missing grouped tree proposal")
            items.append(proposal(engine, q, width, mode=="tree", prepared=prepared))
    return verify_blocks(engine, active, items, cap, eos, True, audit, finished)


@torch.inference_mode()
def run(engine, inputs, drafts, mode, widths, cap, eos, *, audit=False, limit=None, group=None,
        clock=time.perf_counter, sync=torch.cuda.synchronize):
    """Include prompt processing and all waits in the common request clock.

    A group proposes one 31-node tree per active owner in ascending slot order.
    A calibration run stops at the first slot departure or the fixed probe limit.
    Only complete runs can contribute to speed, cost, or answer quality.
    """
    check_shape(mode, widths)
    if group is not None and (mode != "tree" or tuple(widths) != CHAIN or not callable(group)):
        raise ValueError("Grouped drafting requires a callable and fixed 31-node trees")
    n = len(inputs)
    if (n < 1 or len(engine.banks)!=4 or len(drafts)!=4
            or any((d is None)!=(mode=="serial") for d in drafts)
            or mode!="serial" and len({id(d) for d in drafts})!=4
            or limit is not None and (n>4 or type(limit) is not int or limit<1 or audit)):
        raise ValueError("Invalid requests, cache owners, or probe")
    active = {}
    owners, admitted, calls, records = [], [], [], []
    first, done = [None]*n, [None]*n

    def stamp(field, index):
        if field[index] is not None:
            raise ValueError("Duplicate host timestamp")
        field[index] = clock()-before

    def finish(owner):
        stamp(done, active[owner][0])

    sync()
    before = clock()
    while active or len(records)<n:
        for owner in range(4):
            while owner not in active and len(records)<n:
                i = len(records)
                owners.append(owner)
                admitted.append([len(calls), clock()-before])
                q = start(engine, owner, inputs[i], drafts[owner], cap, eos,
                          first=lambda _, j=i:stamp(first, j))
                records.append(q)
                if q.active(cap, eos):
                    active[owner] = i, q
                else:
                    stamp(done, i)
        if not active:
            break
        batch = [active[o][1] for o in sorted(active)]
        live = len(batch)
        if limit is not None and live!=n:
            if not calls:
                raise ValueError("A probe ended during prefill")
            break
        w = widths[live-1]
        t = clock()-before
        step(engine, batch, w, mode, cap, eos, audit, finish, group=group)
        active = {o: v for o,v in active.items() if v[1].active(cap, eos)}
        if limit and (len(calls)+1==limit or len(active)!=live):
            # Charge deferred writes to the last calibration step.
            sync()
        calls.append([live, w, t, clock()-before])
        if limit and (len(calls)==limit or len(active)!=live):
            break
    sync()
    duration = clock()-before
    if len(records)!=n or any(t is None for t in first) or limit is None and any(t is None for t in done):
        raise ValueError("A request failed to start or finish")
    for q in records:
        if audit:
            audit_tree(q.steps, q.answer, eos, cap)
        if len(q.answer)!=1+sum(v[2] for v in q.steps):
            raise ArithmeticError("Recorded token counts differ from visible outputs")
    return dict(first=first, done=done, owners=owners, admitted=admitted,
                rounds=calls, seconds=duration, ids=[q.answer for q in records],
                steps=[q.steps for q in records])
