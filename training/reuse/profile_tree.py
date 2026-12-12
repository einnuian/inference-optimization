"""Measure Qwen verification and argmax at three physical widths."""
from __future__ import annotations

import random
import statistics

import torch

from .fork import pack
from .order_check import routed_model_check


@torch.inference_mode()
def profile(target, warm, repetitions=10):
    if not target.ordered or not target.uniform_norm:
        raise ValueError("Profile the controlled verifier")
    records = []
    noise = 3*torch.randn((1, 15, 16, 16), device=warm.device)
    trees = {k: pack(noise, rows=k, alternatives=2, path_order=True) for k in (15, 31)}
    rng = random.Random(66)
    for start in (63, 128, 512, 1407):
        prefix = warm.repeat(1, 1+start//warm.size(1))[:, :start].contiguous()
        routed_model_check(target, prefix, shared=True, rows=32)
        cursor = target.make_cache()
        pos = target.all_pos[None]
        target(prefix, pos[:, :start], cursor, True, True, logits_to_keep=1)
        ids = pos[:, :32]
        def chain():
            out = target(ids[:, :16], pos[:, start:start+16], cursor, True, True)
            cursor.crop(start)
            return out.logits.argmax(-1)
        def branch(k):
            out = target.verify_tree(ids[:, :k+1], trees[k], cursor, shared=True)
            return out.logits.argmax(-1)
        cases = dict(chain=chain, tree15=lambda: branch(15), tree31=lambda: branch(31))
        values = {k: [] for k in cases}
        order = list(cases)
        for j in range(repetitions+2):
            if not j % 2:
                rng.shuffle(order)
            for key in (order if not j % 2 else reversed(order)):
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                cases[key]()
                b.record()
                b.synchronize()
                if j >= 2:
                    values[key].append(a.elapsed_time(b))
        summary = {k: statistics.median(v) for k, v in values.items()}
        print("VERIFIER MS", start, summary, flush=True)
        records.append(dict(start=start, median_ms=summary, samples_ms=values))
    return records
