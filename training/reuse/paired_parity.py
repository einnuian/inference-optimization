"""Compare all verifier outputs under a controlled change of request count."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .order_check import sample_paths

LENGTHS = ((63, 511), (2047, 64))
WIDTHS = (1, 16, 32)


def compare(left, right, reference, cache):
    """Distinguish changed hidden values from changed greedy decisions."""
    if (left.logits.shape != right.logits.shape or left.logits.shape[0] != 1
            or not left.hidden_states or reference.shape != cache.shape):
        raise ValueError("Mismatched verifier geometry")
    states = list(zip(left.hidden_states, right.hidden_states, strict=True))
    first = next((i for i, (a, b) in enumerate(states) if not torch.equal(a, b)), None)
    equal = (left.logits.argmax(-1) == right.logits.argmax(-1)).sum().item()
    return dict(first_changed_state=first, identical_logits=torch.equal(left.logits, right.logits),
                identical_cache=torch.equal(reference, cache), identical_decisions=equal)


def repeat(prompt, n):
    return prompt.repeat(1, 1+n//prompt.size(1))[:, :n].contiguous()


def challenge(engine, warm, lengths, width):
    blocks, reference, copied = [], [], []
    for owner, n in enumerate(lengths):
        bank = engine.banks[owner]
        prompt = repeat(warm[owner], n)
        bank(prompt, bank.all_pos[None, :n], bank.make_cache(), True, True, logits_to_keep=1)
        tokens = repeat(warm[owner], width)
        tree = None
        if width == 32:
            path, logical, _ = sample_paths(n, width, prompt.device)
            tree = SimpleNamespace(depth=(logical[1:]-n)[None], visible=path[1:, 1:][None])
        block = engine.block(owner, tokens, n, tree)
        blocks.append(block)
        reference.append(engine.verify([block])[0])
        storage = bank.storage[..., n:n+width, :]
        copied.append(storage.clone())
        # An omitted write must not be able to reuse a correct value by accident.
        storage.fill_(float("nan"))
    results = engine.verify(blocks)
    records = []
    for owner, n in enumerate(lengths):
        storage = engine.banks[owner].storage[..., n:n+width, :]
        checks = compare(reference[owner], results[owner], copied[owner], storage)
        records.append(dict(prefix=n, owner=owner, width=width, **checks))
    return records


def validate(records):
    expected = [(length, owner, width) for lengths in LENGTHS for width in WIDTHS
                for owner, length in enumerate(lengths)]
    if ([(x["prefix"], x["owner"], x["width"]) for x in records] != expected
            or any(x["first_changed_state"] is not None or not x["identical_logits"]
                   or not x["identical_cache"] or x["identical_decisions"] != x["width"] for x in records)):
        raise ValueError("Separate and joint GPU calculations diverged or checks are incomplete")


@torch.inference_mode()
def verify(engine, warm):
    checks = [r for n in LENGTHS for w in WIDTHS for r in challenge(engine, warm, n, w)]
    print("CUDA PAIR CHECKS", checks, flush=True)
    validate(checks)
    return checks
