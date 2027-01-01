"""Qualify the projections and private attention caches before any timing."""
from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import torch

from .order_check import sample_paths
from .packet_layout import CAPACITY
from .paired_parity import compare, repeat

LENGTHS = (63, 64, 511, CAPACITY-32)
PRODUCTS = ("query", "key", "up", "down", "vocabulary")
MULTI = tuple(group for n in (2, 3, 4) for group in combinations(range(4), n))


def products(engine, *, linear=None):
    """Use real weights, including the large vocabulary and the split reductions."""
    layer = engine.target.model.layers[0]
    modules = (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.mlp.up_proj,
               layer.mlp.down_proj, engine.target.get_output_embeddings())
    if linear is None:
        linear = engine.banks[0].linear
    records = []
    for label, proj in zip(PRODUCTS, modules, strict=True):
        w = proj.weight
        inputs = torch.randn((1, 128, w.size(1)), device=w.device, dtype=w.dtype)
        singles = torch.cat([linear(part, proj) for part in inputs.split(16, dim=1)], 1)
        for n in (65, 96, 128):
            actual = linear(inputs[:, :n], proj)
            if not torch.equal(actual, singles[:, :n]) or not torch.isfinite(actual).all():
                raise ArithmeticError(f"Projection changed across the row boundary at {label}/{n}")
            records.append([label, n, *w.shape])
    return records


def prefixes(layouts):
    return LENGTHS[:3]+(CAPACITY-max(32, max(w for w,_ in layouts)),)


def challenges(engine, warm, layouts):
    """Check all simultaneous subsets against four standalone graph replays."""
    if len(warm) != 4 or len(engine.banks) != 4 or engine.capacity != CAPACITY:
        raise ValueError("Four private banks and four warmup prompts are required")
    lengths = prefixes(layouts)
    for i, n in enumerate(lengths):
        bank = engine.banks[i]
        bank(repeat(warm[i], n), bank.all_pos[None, :n], bank.make_cache(), True, True,
             logits_to_keep=1)
    checks = []
    for width, routed in layouts:
        refs, blocks, slices, copies = [], [], [], []
        for i, n in enumerate(lengths):
            tokens = repeat(warm[i], width)
            tree = None
            if routed:
                path, logical, _ = sample_paths(n, width, tokens.device)
                tree = SimpleNamespace(depth=(logical[1:]-n)[None], visible=path[1:, 1:][None])
            block = engine.block(i, tokens, n, tree)
            blocks.append(block)
            refs.append(engine.verify([block])[0])
            view = engine.banks[i].storage[..., n:n+width, :]
            slices.append(view)
            copies.append(view.clone())
        for group in MULTI:
            if len(group)*width > 128:
                continue
            for i in group:
                slices[i].fill_(float("nan"))
            batch = engine.verify([blocks[i] for i in group])
            for i, out in zip(group, batch, strict=True):
                record = compare(refs[i], out, copies[i], slices[i])
                checks.append(dict(width=width, routed=routed, owners=list(group), owner=i,
                                   prefix=lengths[i], **record))
    validate(checks, layouts)
    return checks


def validate(checks, layouts):
    lengths = prefixes(layouts)
    expected = [(w, tree, list(g), i, lengths[i]) for w, tree in layouts
                for g in MULTI if len(g)*w <= 128 for i in g]
    if [(r["width"], r["routed"], r["owners"], r["owner"], r["prefix"]) for r in checks] != expected:
        raise ValueError("Expected every group, owner and prefix length exactly once per layout")
    for row in checks:
        if (row["first_changed_state"] is not None or row["identical_decisions"] != row["width"]
                or not row["identical_cache"] or not row["identical_logits"]):
            raise ArithmeticError(f"Concurrent verification changed the calculation: {row}")
