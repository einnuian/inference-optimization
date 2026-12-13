"""Compare individual Qwen calls with complete and partially occupied queues."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .order_check import sample_paths
from .paired_parity import compare, repeat

# Physical row counts include the current token. None means an idle owner.
GEOMETRY = (
    ("serial", (1, 1, 1, 1)), ("chain", (16, 16, 16, 16)),
    ("tree", (16, 16, 16, 16)), ("tree", (16, None, 32, 16)),
    ("tree", (None, 32, None, 32)),
)
LENGTHS = (63, 511, 2047, 64)
CPU_LENGTHS = (63, 127, 255, 64)


def validate(records, *, fixed):
    lengths = LENGTHS if fixed else CPU_LENGTHS
    expected = [(mode, i, lengths[i], w) for mode, sizes in GEOMETRY
                for i, w in enumerate(sizes) if w is not None]
    if [(r["mode"], r["owner"], r["prefix"], r["width"]) for r in records] != expected:
        raise ValueError("Missing owner, changed prefix length or altered tree layout")
    for r in records:
        if (not r["finite"] or not 0 <= r["identical_decisions"] <= r["width"]
                or fixed and (r["first_changed_state"] is not None or not r["identical_logits"]
                              or not r["identical_cache"] or r["identical_decisions"] != r["width"])):
            raise ValueError("Invalid numerical output or changed GPU calculation")


@torch.inference_mode()
def probe(engine, prompts):
    """Compare live caches against four standalone computations, including every node."""
    if len(prompts) < 2 or len(engine.banks) != 4:
        raise ValueError("Use four cache banks and at least two warmup prompts")
    lengths = LENGTHS if engine.fixed else CPU_LENGTHS
    records = []
    for mode, widths in GEOMETRY:
        blocks, refs = [], []
        for owner, width in enumerate(widths):
            if width is None:
                continue
            n = lengths[owner]
            bank = engine.banks[owner]
            text = prompts[owner % len(prompts)]
            p = repeat(text, n)
            bank(p, bank.all_pos[None, :n], bank.make_cache(), True, True, logits_to_keep=1)
            tokens = repeat(text, width)
            tree = None
            if mode == "tree":
                mask, logical, _ = sample_paths(n, width, tokens.device)
                tree = SimpleNamespace(depth=(logical[1:]-n)[None], visible=mask[1:, 1:][None])
            block = engine.block(owner, tokens, n, tree)
            blocks.append(block)
            solo, = engine.verify([block])
            where = bank.storage[..., n:n+width, :]
            refs.append((solo, where.clone(), where))
            where.fill_(float("nan"))
        outcomes = engine.verify(blocks)
        for block, (solo, saved, where), out in zip(blocks, refs, outcomes, strict=True):
            w = block.tokens.size(1)
            checks = compare(solo, out, saved, where)
            valid = all(bool(torch.isfinite(x).all()) for x in (saved, where, solo.logits, out.logits))
            records.append(dict(mode=mode, owner=block.owner, width=w, prefix=lengths[block.owner],
                                finite=valid, **checks))
    validate(records, fixed=engine.fixed)
    return records
