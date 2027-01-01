"""Check Compact projection, ownership and graph replay before timing."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .compact import Config
from .draft_replay import subsets
from .fork import Packed
from .group_graph import same
from .mtp_tree import MarkovTree
from .packet_layout import CAPACITY
from .paired_parity import repeat

LENGTHS = (1, Config.window, 511, CAPACITY-32)
COUNTS = {"changed_scores": Config.slots*Config.vocab, "changed_ids": 31, "changed_tree_rows": 31}
CHECKS = ("private_inputs", "same_eager", "projection_checked", "replay_checked")


def validate(records):
    """Require one observation per owner in every nonempty subset."""
    expected = [(key, i) for key in subsets() for i in key]
    if type(records) is not list or len(records) != len(expected):
        raise ValueError("Incomplete Compact qualification")
    for row, (key, i) in zip(records, expected, strict=True):
        if (type(row) is not dict or type(row.get("owners")) is not list
                or tuple(row["owners"]) != key or any(type(j) is not int for j in row["owners"])
                or type(row.get("owner")) is not int or row["owner"] != i
                or type(row.get("prefix")) is not int or row["prefix"] != LENGTHS[i]
                or any(row.get(k) is not True for k in CHECKS)
                or any(type(row.get(k)) is not int or not 0 <= row[k] <= n for k, n in COUNTS.items())
                or row.get("same_original") is not (row["changed_ids"] == row["changed_tree_rows"] == 0)
                or not row["same_original"] and not row["changed_scores"]
                or len(key) == 1 and any(row[k] for k in COUNTS)):
            raise ValueError("Invalid Compact projection, tree or replay evidence")


def _fields(result):
    ids, tree = result
    return ids, tree.lane, tree.depth, tree.visible, tree.parent


def _snapshot(result):
    ids, *fields = [x.clone() for x in _fields(result)]
    return ids, Packed(*fields)


def _captured(group, key):
    if len(key) == 1:
        d = group.states[key[0]]
        return ((d.output, d.refiner.tree),)
    return group.graphs[key][1]


def _bindings(group):
    """Keep singleton grids and every captured output attached to their original storage."""
    refs = []
    storage = set()
    for d in group.states:
        refs.extend((id(d.graph), id(d.refiner), id(d.refiner.grid), id(d.refiner.tree)))
        refs.extend((id(t), t.data_ptr()) for t in (d.anchor, d.length, *d.views,
                                                   d.refiner.grid.candidates, d.refiner.grid.scores))
    for key in subsets():
        if len(key) > 1:
            refs.append(id(group.graphs[key][0]))
        for result in _captured(group, key):
            # Lane, depth and parent share one allocation within each tree.
            current = {t.untyped_storage().data_ptr() for t in _fields(result)}
            if storage.intersection(current):
                raise ValueError("Compact captures share output storage")
            storage.update(current)
            refs.append(id(result[1]))
            refs.extend((id(t), t.data_ptr()) for t in _fields(result))
    return refs


def _inputs(request):
    d = request.draft
    return request.buffer, d.anchor, d.length, *d.views, *d.raw


def _check_inputs(requests, snapshots):
    for r, snapshot in zip(requests, snapshots, strict=True):
        if (r.draft.cursor != LENGTHS[r.owner] or r.cache.get_seq_length() != LENGTHS[r.owner]
                or any(a is not b or not torch.equal(a, original)
                       for a, (b, original) in zip(_inputs(r), snapshot, strict=True))):
            raise ArithmeticError("Compact changed an active or inactive owner input")


def _prefill(d, bank, prompt, i):
    n = LENGTHS[i]
    tokens = repeat(prompt, n+1)
    pos, cache = bank.all_pos[None], bank.make_cache()
    out = bank(tokens[:, :n], pos[:, :n], cache, True, True, logits_to_keep=1)
    tokens[:, n] = out.logits[:, -1].argmax(-1)
    d.begin(tokens, out, pos, n)
    d.check(tokens, n)
    d.stage(tokens, n)
    window = min(n, d.model.c.window)
    if (d.length.item() != window or not torch.equal(d.anchor, tokens[:, n])
            or any(not torch.equal(raw, out.hidden_states[tap+1][0, n-window:n])
                   or not torch.equal(view[:window], raw)
                   for tap, raw, view in zip(d.model.c.taps, d.raw, d.views, strict=True))):
        raise ArithmeticError("Compact staged the wrong prefix or anchor")
    return SimpleNamespace(owner=i, draft=d, buffer=tokens, cache=cache)


def _eager(group, key, hidden):
    """Rebuild the projection from private owner rows and check the exact head invocation."""
    head = group.states[0].head
    rows = hidden[key[0]] if len(key) == 1 else torch.cat([hidden[i][0] for i in key])
    scores = F.linear(rows, head.weight)
    calls = []
    with head.register_forward_hook(lambda m, args, y: calls.append((args[0], y))):
        eager = group.forward(key)
    if (len(calls) != 1 or not torch.equal(calls[0][0], rows)
            or not torch.equal(calls[0][1], scores) or not torch.isfinite(scores).all()):
        raise ArithmeticError("Compact changed the shared vocabulary projection")
    scores = scores.reshape(len(key), Config.slots, -1)
    for i, logits, result in zip(key, scores, eager, strict=True):
        d = group.states[i]
        refiner = MarkovTree("best", 31)
        ids = refiner.select(d.markov_head, logits[None], d.anchor)
        if not same(result, (ids, refiner.tree)):
            raise ArithmeticError("Compact routed the wrong scores to an owner")
    return eager, scores


def _invalidate_inputs(draft):
    """Require staging to refresh every valid row, the window length and the anchor."""
    draft.anchor.add_(1).remainder_(draft.model.c.vocab)
    draft.length.zero_()
    for dst, raw in zip(draft.views, draft.raw, strict=True):
        # Keep finite values even if the replay skips a copy.
        dst[:len(raw)].copy_(raw == 0)


def _poison(buffers, eager):
    """Require a fresh write for every ID, edge and visibility bit."""
    for output, expected in zip(buffers, eager, strict=True):
        for dst, src in zip(_fields(output), _fields(expected), strict=True):
            if dst.dtype == torch.bool:
                dst.copy_(~src)
            else:
                dst.fill_(-1)


def _differences(result, original):
    ids, *tree = _fields(result)
    tokens, *reference = _fields(original)
    changed = [(a != b).reshape(31, -1).any(1) for a, b in zip(tree, reference, strict=True)]
    return (ids != tokens).sum().item(), torch.stack(changed).any(0).sum().item()


@torch.inference_mode()
def qualify(engine, group, warm):
    """Compare the real request path with independent owner projections and eager trees."""
    if (not group.fixed or any(d.graph is None for d in group.states)
            or set(group.graphs) != {k for k in subsets() if len(k) > 1}
            or engine.capacity != CAPACITY):
        raise ValueError("Capture every Compact graph at the registered capacity")
    bindings = _bindings(group)
    requests = [_prefill(d, bank, prompt, i) for i, (d, bank, prompt) in enumerate(
        zip(group.states, engine.banks, warm, strict=True))]
    snapshots = [[(t, t.clone()) for t in _inputs(r)] for r in requests]
    raw = [t.untyped_storage().data_ptr() for d in group.states for t in d.raw]
    if len(set(raw)) != len(raw):
        raise ValueError("Owners share Compact history storage")
    hidden = [d.model(d.model.memory(d.views), d.length, d.embed(d.anchor)) for d in group.states]
    references, records = [], []
    for r, rows in zip(requests, hidden, strict=True):
        d = r.draft
        block, _ = d.propose(r.buffer, d.cursor)
        references.append((_snapshot((block.ids, d.refiner.tree)), F.linear(rows, d.head.weight)[0]))
    _check_inputs(requests, snapshots)
    for key in subsets():
        eager, scores = _eager(group, key, hidden)
        _check_inputs(requests, snapshots)
        if _bindings(group) != bindings:
            raise ArithmeticError("Eager evaluation replaced a captured Compact binding")
        buffers = _captured(group, key)
        _poison(buffers, eager)
        for i in key:
            _invalidate_inputs(group.states[i])
        results = group([requests[i] for i in key])
        _check_inputs(requests, snapshots)
        if _bindings(group) != bindings:
            raise ArithmeticError("Replay replaced a captured Compact binding")
        for i, (original, _) in enumerate(references):
            if not same(original, _captured(group, (i,))[0]):
                raise ArithmeticError("Compact replay changed or skipped a singleton output")
        for i, result, buf, expected, logits in zip(key, results, buffers, eager, scores, strict=True):
            if (any(a is not b for a, b in zip(_fields(result), _fields(buf), strict=True))
                    or not same(result, expected)):
                raise ArithmeticError("Compact replay changed or skipped a captured output")
            original, single = references[i]
            ids, tree = _differences(result, original)
            records.append(dict(owners=list(key), owner=i, prefix=LENGTHS[i], private_inputs=True,
                                same_eager=True, projection_checked=True, replay_checked=True,
                                same_original=not (ids or tree), changed_ids=ids, changed_tree_rows=tree,
                                changed_scores=(single != logits).sum().item()))
    validate(records)
    return records
