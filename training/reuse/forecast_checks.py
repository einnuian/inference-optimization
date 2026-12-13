"""Audit packed DSpine against full scores on identical, forced confirmed histories."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
import math

import torch

from .adaptive_depth import LONG
from .best import audit
from .forecast_graph import RequestVocabulary, VocabularyPass
from .forecast_vocab import CONTEXT, CORE, RESERVE, RULES, choose
from .verify_latency import require_equal
from .vocabulary import top16


LENGTHS = (63, 7)
ADVANCES = (0, 24, 1, 13)
POLICIES = {f"graph-tree-best31-d23-{rule}-{k}-flex-shared": (rule, k)
            for k in CORE for rule in RULES}


def prepare(parts, target, capacity, order, *, capture, scope=lambda _: nullcontext()):
    with scope(LONG):
        control = VocabularyPass(parts, "dspine", LONG, target, capacity)
        control.pack = None
        if capture:
            control.capture()
    runners = {}
    for policy, (rule, k) in POLICIES.items():
        with scope(policy):
            v = RequestVocabulary(parts, target, capacity, order, k, rule, capture=capture)
        if v.policy != policy:
            raise ValueError("Unexpected DSpine policy name")
        runners[policy] = v
    return control, runners


def validate(rows):
    expected = [(n, j, rule, k) for n in LENGTHS for j in range(len(ADVANCES))
                for rule, k in POLICIES.values()]
    if [(r["prefix"], r["step"], r["rule"], r["size"]) for r in rows] != expected:
        raise ValueError("Missing vocabulary, request or switch")
    for r in rows:
        full = r["step"] == 0 and r["rule"] != "fixed"
        v = 151936 if full else r["size"]
        if (r["anchor"] != r["prefix"]+sum(ADVANCES[:r["step"]+1])
                or r["projected"] != v or r["scores"] != 23*v
                or not 0 <= r["different"] <= r["scores"] or not 0 <= r["changed_sets"] <= 23
                or not 0 <= r["mean_error"] <= r["max_error"] or not math.isfinite(r["max_error"])
                or (r["max_error"] == 0) != (r["different"] == 0)
                or (full and (r["different"] or not r["same_full_tree"]))
                or (not full and not r["different"] and r["changed_sets"])
                or type(r["same_full_tree"]) is not bool):
            raise ValueError("Inconsistent packed projection receipt")


def compare(pack, active, control, expected, block, original, *, full):
    """Separate output matrix rounding from dropping vocabulary entries."""
    require_equal(active.last_hidden, control.last_hidden, "hidden states before packing")
    candidates, values = active.refiner.last_grid
    if (candidates.shape != (1, 23, 16) or block.ids.shape != (1, 31) or
            values.shape != (1, 23, 16, 16) or not torch.isfinite(values).all()):
        raise ValueError("Invalid proposal or conditional table")
    tree = active.refiner.tree
    audit(tree, values.float().log_softmax(-1))
    require_equal(block.ids, tree.tokens(candidates), "tokens under live tree")
    if full:
        scores, ref = active.last_scores, control.last_scores
        require_equal(scores, ref, "unrestricted opening proposal scores")
        require_equal(candidates, control.refiner.last_grid[0], "unrestricted opening shortlist")
    else:
        # The physical row order has no influence on the tie rule.
        ids, indices = pack.ids.sort()
        require_equal(ids, expected, "request-specific IDs")
        scores = active.last_scores.index_select(-1, indices)
        ref = control.last_scores.index_select(-1, ids)
        require_equal(candidates[0], ids[top16(scores)], "physical shortlist and tie order")
    delta = (scores.float()-ref.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Invalid vocabulary scores")
    full_tree = control.refiner.tree
    same = torch.equal(block.ids, original.ids) and all(torch.equal(getattr(tree, field), getattr(full_tree, field))
                                                       for field in ("parent", "visible", "depth"))
    return dict(scores=delta.numel(), different=int(torch.count_nonzero(delta)),
                mean_error=float(delta.mean()), max_error=float(delta.max()), projected=ref.size(-1),
                changed_sets=int((top16(scores) != top16(ref)).any(-1).sum()), same_full_tree=same)


def forced(control, runners, order, tokens, hidden, start, *, reserve=RESERVE, context=CONTEXT):
    """Follow a full success with a one-token advance. Exercise the old and new row buffers."""
    if tokens.ndim != 2 or tokens.shape[0] != 1 or tokens.size(1) <= start+sum(ADVANCES):
        raise ValueError("Insufficient committed sequence")
    def chunk(lo, hi):
        return SimpleNamespace(hidden_states={j+1: hidden[j+1][:, lo:hi] for j in control.model.target_layer_ids})
    arm = [control, *runners.values()]
    for d in arm:
        d.begin(tokens[:, :start+1], chunk(0, start), None, start)
    sizes = tuple(dict.fromkeys(v.size for v in runners.values()))
    rows, cursor = [], start
    for j, stride in enumerate(ADVANCES):
        if stride:
            for d in arm:
                d.collect(chunk(cursor, cursor+stride), stride)
            cursor += stride
        seq = tokens[:, :cursor+1]
        original = control.propose(seq, cursor)[0]
        if j == 0:
            kept = choose(order, seq[0], control.last_scores, sizes=sizes, reserve=reserve, context=context)
        for v in runners.values():
            block = v.propose(seq, cursor)[0]
            expected = kept[v.rule, v.size]
            full = j == 0 and v.rule != "fixed"
            active = v.first if full else v.reduced
            if (v.full_calls != int(v.rule != "fixed") or v.rounds != j+1 or v.cursor != cursor
                    or v.model is not control.model or active.bank is not v.reduced.bank):
                raise ValueError("Incorrect phase, backbone or prefix advancement")
            if j == 0:
                require_equal(v.pack.ids.sort().values, expected, "frozen vocabulary")
                require_equal(v.pack.packed, v.pack.weight.index_select(0, v.pack.ids), "packed weights")
            stats = compare(v.pack, active, control, expected, block, original, full=full)
            rows.append(dict(prefix=start, step=j, anchor=cursor, rule=v.rule, size=v.size, **stats))
    return rows
