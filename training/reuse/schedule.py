"""Batch-one DSpark length controls. See Algorithm 1 in arXiv:2607.05147.

The staged checkpoint supplies raw confidence scores. The capacity curve below
profiles the current single-request verifier. There is no production batcher
or extra calibration set in this development comparison.
"""
from __future__ import annotations

import math
import random
import statistics
import time

import torch


def admit(probabilities, latency):
    """Stop at the first extension that fails to improve expected throughput."""
    if len(latency) < len(probabilities)+1 or any(t <= 0 or not math.isfinite(t) for t in latency):
        raise ValueError("Expected a positive service time per width, including the anchor")
    best = 1./latency[0]
    survival, expected = 1., 1.
    for width, p in enumerate(probabilities, 1):
        if not 0. <= p <= 1.:
            raise ValueError("Invalid probability")
        survival *= p
        expected += survival
        rate = expected/latency[width]
        if rate <= best:
            return width-1
        best = rate
    return len(probabilities)


def trim(model, hidden, noise, ids, mode, latency):
    from deepspec.eval.dspark.draft_ops import _confident_prefix_length, _predict_confidence_logits
    n = ids.size(1)
    logits = _predict_confidence_logits(model, proposal_hidden_states=hidden,
                                        draft_input_ids=noise, sampled_tokens=ids, block_size=n)
    if logits is None or tuple(logits.shape) != (1, n):
        raise ValueError("Missing confidence estimates")
    if mode == "half":
        width = _confident_prefix_length(logits, block_size=n, threshold=.5)
    elif mode == "schedule":
        width = admit(logits[0].sigmoid().tolist(), latency)
    else:
        raise ValueError(mode)
    return ids[:, :width]


@torch.inference_mode()
def profile_steps(target, prompt, repeats=11):
    """Measure synchronous target calls at one fixed prefix, in random width order."""
    n = prompt.size(1)
    widths = sorted(target.graphs)
    if widths != list(range(1, 17)) or n+16 > target.capacity:
        raise ValueError("Require a graph at every verifier width")
    cache = target.make_cache()
    pos = target.all_pos[None]
    target(prompt, pos[:, :n], cache, True, False, logits_to_keep=1)
    ids = prompt.new_zeros((1, 16))
    samples = {k: [] for k in widths}
    rng = random.Random(42)
    for i in range(repeats+2):
        rng.shuffle(widths)
        for k in widths:
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = target(ids[:, :k], pos[:, n:n+k], cache, True, True)
            out.logits.argmax(-1)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            if i >= 2:
                samples[k].append(elapsed)
            cache.crop(n)
    latency = [statistics.median(samples[k]) for k in sorted(widths)]
    return dict(seconds=latency, samples=samples, prefix_tokens=n, repeats=repeats)
