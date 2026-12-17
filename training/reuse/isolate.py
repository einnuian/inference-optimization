"""Measure where row count first affects Qwen on the exact same input prefix."""
from __future__ import annotations

from collections import defaultdict

import torch

from .decode import generate


def first_changed(narrow, wide):
    if not narrow or list(narrow) != list(wide):
        raise ValueError("Different trace keys")
    names = list(narrow)
    values = []
    for key in names:
        left, right = narrow[key], wide[key]
        if left.shape != right.shape:
            raise ValueError("Different trace shapes")
        values.append((left != right).reshape(left.size(1), -1).sum(-1))
    diff = torch.stack(values)
    totals = diff.sum(dim=1).tolist()
    row = next((i for i, n in enumerate(totals) if n), None)
    if row is None:
        return dict(identical=True)
    name = names[row]
    a, b = narrow[name], wide[name]
    return dict(identical=False, layer=name[0], operation=name[1],
                changed=totals[row], elements=a.numel(), by_row=diff[row].tolist(),
                max_delta=float((a.float()-b.float()).abs().max()))


def trace(model, ids, start, width):
    saved = defaultdict(list)
    def log(i, **kwargs):
        for key, value in kwargs.items():
            saved[i, key].append(value)
    for j in range(0, ids.size(1), width):
        at = start+j
        x = ids[:, j:j+width]
        y = model.step(x, model.all_pos[at:at+x.size(1)], observe=log)
        log(len(model.bank), final_norm=y.hidden_states[-1], logits=y.logits)
    return {k: torch.cat(v, 1) for k, v in saved.items()}


@torch.inference_mode()
def check_ops(model, prompt, count=32):
    if model.graphs or count % 16:
        raise ValueError("Trace before capture in complete blocks")
    # The same immutable prefill and the same target tokens precede each experiment.
    n = prompt.size(1)
    tokens, _ = generate(model.original, prompt, None, count, set())
    ids = prompt.new_tensor([tokens])
    model(prompt, model.all_pos[:n][None], model.make_cache(), True, False, logits_to_keep=1)
    old = model.ordered, model.uniform_norm, model.uniform_silu
    records = []
    try:
        for ordered, norm, silu in [(False, False, False), (True, False, False),
                                    (True, True, False), (True, False, True), (True, True, True)]:
            model.ordered, model.uniform_norm, model.uniform_silu = ordered, norm, silu
            ref = trace(model, ids, n, 1)
            # Repeating the serial execution identifies run-to-run variation separately.
            for width in [1, 8, 16]:
                result = first_changed(ref, trace(model, ids, n, width))
                record = dict(ordered=ordered, norm=norm, silu=silu, width=width, **result)
                records.append(record)
                print("ISOLATE", record, flush=True)
            del ref
    finally:
        model.ordered, model.uniform_norm, model.uniform_silu = old
    return records
