"""Capture every allowed four-cache layout and verify each against separate calls."""
from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import torch

from .graphdraft import GraphDraft, GraphTree
from .native_panel import LIMIT
from .order_check import sample_paths
from .paired_parity import compare, repeat
from .paired_qwen import PairedQwen
from .slot_decode import POLICIES
from .slot_parity import LENGTHS


def layouts():
    """Enumerate ownership independently of the scheduler and its arrival order."""
    for n in range(1, 5):
        for group in combinations(range(4), n):
            for w, routed in ((1, False), (16, False), (16, True), (32, True), (64, True)):
                if w*n <= 64:
                    yield tuple((j, w, routed) for j in group)
            if n == 3:
                for oldest in group:
                    yield tuple((j, 32 if j == oldest else 16, True) for j in group)


def block(engine, owner, width, routed, prompt=None):
    start = LENGTHS[owner] if prompt is not None else 1
    device = engine.banks[owner].all_pos.device
    tokens = (torch.zeros((1, width), dtype=torch.long, device=device) if prompt is None
              else repeat(prompt, width))
    tree = None
    if routed:
        visible, pos, _ = sample_paths(start, width, device)
        tree = SimpleNamespace(visible=visible[1:, 1:][None], depth=(pos[1:]-start)[None])
    return engine.block(owner, tokens, start, tree)


def prepare(net, weights):
    engine = PairedQwen(net, LIMIT, owners=4)
    for bank in engine.banks:
        bank.uniform_norm = bank.uniform_silu = True
    for layout in layouts():
        engine.capture([block(engine, *key) for key in layout])
    if set(engine.graphs) != set(layouts()):
        raise ValueError("Incomplete graph capture")
    drafts = {None: (None,)*4}
    for policy in POLICIES.values():
        name = policy.draft
        if name in drafts:
            continue
        cls = GraphTree if name.startswith("graph-tree-") else GraphDraft
        states = tuple(cls(weights, "dspine", name, net, LIMIT) for _ in range(4))
        for draft in states:
            draft.capture()
        drafts[name] = states
    return engine, drafts


def validate(records):
    expected = [(i, owner, width, routed, LENGTHS[owner])
                for i, layout in enumerate(layouts()) for owner, width, routed in layout]
    actual = [(r["layout"], r["owner"], r["width"], r["routed"], r["prefix"]) for r in records]
    if expected != actual:
        raise ValueError("Wrong owner, width, prefix, attention rule or coverage")
    for r in records:
        if (r["finite"] is not True or r["first_changed_state"] is not None
                or r["identical_cache"] is not True or r["identical_logits"] is not True
                or type(r["identical_decisions"]) is not int or r["identical_decisions"] != r["width"]):
            raise ValueError("Grouped verification changed a state, score, cache or decision")


@torch.inference_mode()
def replay(engine, prompts):
    """Check separate eager calls against captured outputs before collecting times."""
    if len(prompts) < 2 or len(engine.banks) != 4:
        raise ValueError("Need four cache banks and at least two warmup prompts")
    for i, bank in enumerate(engine.banks):
        n = LENGTHS[i]
        tokens = repeat(prompts[i % len(prompts)], n)
        bank(tokens, bank.all_pos[None, :n], bank.make_cache(), True, True, logits_to_keep=1)
    # References are independent, uncaptured results. Different group sizes can
    # reuse them since each owner retains the same prompt and absolute positions.
    refs, records = {}, []
    for j, layout in enumerate(layouts()):
        blocks = []
        for key in layout:
            owner, width, _ = key
            n = LENGTHS[owner]
            b = block(engine, *key, prompts[owner % len(prompts)])
            if key not in refs:
                solo, = engine.step([b])
                where = engine.banks[owner].storage[..., n:n+width, :]
                refs[key] = solo, where.clone(), where
            refs[key][2].fill_(float("nan"))
            blocks.append(b)
        results = engine.verify(blocks)
        for key, out in zip(layout, results, strict=True):
            owner, width, routed = key
            solo, saved, where = refs[key]
            ok = all(bool(torch.isfinite(x).all()) for x in (saved, where, solo.logits, out.logits))
            records.append(dict(layout=j, owner=owner, width=width, routed=routed,
                                prefix=LENGTHS[owner], finite=ok, **compare(solo, out, saved, where)))
    return records
