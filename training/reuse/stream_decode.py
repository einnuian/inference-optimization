"""Keep up to two independent speculative decoding requests in flight."""
from __future__ import annotations

import torch

from .paired_decode import MAX_MATCHES, POLICIES, start, verify_round
from .tree import audit_tree


@torch.inference_mode()
def generate(engine, prompts, drafts, policy, cap, eos, *, refill, audit=False, finished=None):
    """Process a queue available at time zero with two independent cache owners.

    In fixed pairs, a new pair starts only after both active requests stop.
    In refill mode, admit the oldest waiting request into the first free slot.
    Prefill runs synchronously on the same device in both cases.
    """
    if (type(refill) is not bool or not prompts or policy not in POLICIES or len(drafts) != 2
            or (policy == "serial" and any(x is not None for x in drafts))
            or (policy != "serial" and (drafts[0] is drafts[1] or any(x is None for x in drafts)))):
        raise ValueError("Require a policy, a queue and two independent draft states")
    slots = {}
    cursor = calls = 0
    results = [None]*len(prompts)
    starts = []

    def release(slot):
        i, request = slots.pop(slot)
        if finished is not None:
            finished(i)
        results[i] = (request.answer, request.steps)

    while cursor < len(prompts) or slots:
        # Fixed pairs reserve both owners, including when the first prefill
        # yields EOS. Refill can admit another request at the very same round.
        while cursor < len(prompts) and len(slots) < 2 and (refill or not slots):
            owners = [k for k in (0, 1) if k not in slots]
            if refill:
                owners = owners[:1]
            for owner in owners:
                if cursor == len(prompts):
                    break
                r = start(engine, owner, prompts[cursor], drafts[owner], cap, eos)
                starts.append((owner, calls))
                slots[owner] = (cursor, r)
                cursor += 1
                if not r.active(cap, eos):
                    release(owner)
        if slots:
            active = [slots[k][1] for k in sorted(slots)]
            calls += verify_round(engine, active, policy, cap, eos, True, audit, release)
    if audit:
        for ids, steps in results:
            audit_tree(steps, ids, eos, cap)
    return results, starts, calls


def check(requests, starts, calls, cap, eos, policy, refill):
    """Reconstruct ownership and tree widths from the saved advances."""
    if (not requests or type(refill) is not bool or policy not in POLICIES or type(calls) is not int
            or not 0 <= calls <= len(requests)*(cap-1) or len(starts) != len(requests)):
        raise ValueError("Invalid stream or total call count")
    free = [0, 0]
    active = [0]*calls
    for i, ((ids, steps), rec) in enumerate(zip(requests, starts, strict=True)):
        if (not 1 <= len(ids) <= cap or any(t in eos for t in ids[:-1])
                or len(ids) < cap and ids[-1] not in eos or 1+sum(s[2] for s in steps) != len(ids)):
            raise ValueError("Wrong length or termination")
        if refill:
            slot = int(free[0] > free[1])
            when = free[slot]
        else:
            slot = i % 2
            when = max(free) if not slot else starts[i-1][1]
        if tuple(rec) != (slot, when) or when+len(steps) > calls:
            raise ValueError("Stale owner, delayed admission or overlapping requests")
        free[slot] = when+len(steps)
        for j in range(when, free[slot]):
            active[j] += 1
    if max(free) != calls or any(n not in (1, 2) for n in active):
        raise ValueError("Missing calls or missing active requests")
    for (_, steps), (_, when) in zip(requests, starts, strict=True):
        for j, (width, hits, advance, reused, *_) in enumerate(steps):
            expect = {"serial": 0, "chain": 15}.get(policy, 31)
            if policy == "expand" and active[when+j] == 1:
                expect = 63
            if (width != expect or reused or not 0 <= hits <= min(MAX_MATCHES[policy], advance)
                    or advance < 1 or advance-hits not in (0, 1)
                    or (j+1 < len(steps) and hits == advance)):
                raise ValueError("Unexpected tree shape or accepted path")
    return dict(calls=calls, checks=sum(active), shared=active.count(2), solo=active.count(1),
                lengths=[len(steps) for _, steps in requests])
