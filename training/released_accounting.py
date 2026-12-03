"""Account for native submitted proposals, output clipping, and target tokens."""
from collections import Counter


def eager_decisions(block, target):
    """The native target call sees anchor + draft; target[j] scores block[j+1]."""
    if not block or len(target) != len(block):
        raise ValueError("Verifier logits must cover anchor plus every submitted proposal")
    width = len(block) - 1
    matched = 0
    while matched < width and block[matched + 1] == target[matched]:
        matched += 1
    return {"submitted": width, "accepted_before_stop": matched,
            "tokens":block[1:1 + matched] + [target[matched]]}


def account(events, completion, eos, cap):
    """Reconcile all native calls with the exposed token IDs, including any terminal stop token."""
    if not completion or len(completion) > cap:
        raise ValueError("Invalid native completion length")
    if any(t in eos for t in completion[:-1]) or (len(completion) < cap and completion[-1] not in eos):
        raise ValueError("Completion violates the stop policy")
    counts = Counter()
    position = 0
    rounds = []
    for e in events:
        w, a, tokens = e["submitted"], e["accepted_before_stop"], e["tokens"]
        if w is None:
            if a or len(tokens) != 1:
                raise ValueError("A target-only sampling event produces one token")
        elif not 0 <= a <= w <= 7 or len(tokens) != a + 1:
            raise ValueError("Invalid speculative verification event")
        if w is not None:
            counts["verification_rounds"] += 1
            counts["submitted"] += w
            counts["accepted_before_stop"] += a
        kept = min(len(tokens),len(completion) - position)
        if tokens[:kept] != completion[position:position + kept]:
            raise ValueError(f"Native trace diverged from completion at {position}")
        if w is None:
            if kept:
                counts["target_only_tokens"] += 1
        else:
            accepted = min(kept,a)
            bonus = int(kept > a and a == w and w > 0)
            correction = int(kept > a and a < w)
            unassisted = int(kept > a and w == 0)
            counts.update(accepted_emitted=accepted, bonus_emitted=bonus, correction_emitted=correction,
                          target_only_tokens=unassisted)
            rounds.append({"submitted":w,"accepted_before_stop":a,"accepted_emitted":accepted,
                           "bonus_emitted":bonus,"correction_emitted":correction,"emitted":kept})
        position += kept
    if position != len(completion) or sum(counts[k] for k in (
            "accepted_emitted","bonus_emitted","correction_emitted","target_only_tokens")) != position:
        raise ValueError("Native verification events do not cover the emitted completion")
    return {"rounds":rounds,"totals":{k:counts[k] for k in ("verification_rounds","submitted","accepted_before_stop",
            "accepted_emitted","bonus_emitted","correction_emitted","target_only_tokens")} | {"emitted":position}}


def schedule(methods):
    """Rotate method order and alternate the AR/draft order across three warmed repetitions."""
    cells = []
    for repeat, shift in enumerate((0,2,4)):
        rotated = methods[shift:] + methods[:shift]
        for i, method in enumerate(rotated):
            arms = ("ar","draft") if (repeat + methods.index(method)) % 2 == 0 else ("draft","ar")
            cells.extend((repeat,method,arm) for arm in arms)
    return cells
