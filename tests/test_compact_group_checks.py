"""Exercise Compact qualification with CPU stand-ins for persistent CUDA outputs."""
from copy import copy
import json
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact_group import setup
from training.reuse.compact_group_checks import LENGTHS, qualify, validate
from training.reuse.draft_replay import subsets
from training.reuse.packet_layout import CAPACITY
from training.reuse.static import Cursor


def draft_receipt():
    return [dict(owners=list(key), owner=i, prefix=LENGTHS[i], private_inputs=True,
                 same_eager=True, projection_checked=True, replay_checked=True,
                 same_original=True, changed_ids=0, changed_tree_rows=0, changed_scores=0)
            for key in subsets() for i in key]


class Bank:
    make_cache = Cursor
    all_pos = torch.arange(CAPACITY)

    def __init__(self, embed):
        self.embed = embed

    def __call__(self, ids, pos, cache, use_cache, hidden, logits_to_keep):
        cache.size = ids.size(1)
        x = self.embed(ids)
        logits = torch.nn.functional.one_hot((ids[:, -1:]+1) % 64, 64)
        return NS(logits=logits, hidden_states=(None, x, -x))


class Replay:
    def __init__(self, group, key, outputs):
        self.group, self.key, self.outputs = group, key, outputs
        self.calls = 0

    def replay(self):
        self.calls += 1
        for (ids, tree), (dest, packed) in zip(self.group.forward(self.key), self.outputs, strict=True):
            dest.copy_(ids)
            for field in ("lane", "depth", "parent", "visible"):
                getattr(packed, field).copy_(getattr(tree, field))


@torch.inference_mode()
def fixture():
    states, requests, group = setup()
    engine = NS(capacity=CAPACITY, banks=[Bank(d.embed) for d in states])
    prompts = [r.buffer[:, :i+3] for i, r in enumerate(requests)]
    group.fixed = True
    for key in subsets():
        if len(key) == 1:
            d = states[key[0]]
            d.output = d.forward()
            d.graph = Replay(group, key, ((d.output, d.refiner.tree),))
        else:
            outputs = group.forward(key)
            group.graphs[key] = Replay(group, key, outputs), outputs
    return engine, group, prompts


class TestCompactChecks(TestCase):
    def test_complete_replay(self):
        engine, group, warm = fixture()
        records = qualify(engine, group, warm)
        validate(json.loads(json.dumps(records)))
        self.assertEqual(len(records), 32)
        self.assertEqual([d.cursor for d in group.states], [1, 32, 511, CAPACITY-32])
        self.assertTrue(all(d.graph.calls == 2 for d in group.states))
        self.assertTrue(all(graph.calls == 1 for graph, _ in group.graphs.values()))
        self.assertTrue(all(r["same_original"] for r in records))

    def test_count_changed_group_scores_and_ids_by_owner(self):
        engine, group, warm = fixture()
        head = group.states[0].head
        linear = torch.nn.functional.linear

        def shifted(x, weight, bias=None):
            scores = linear(x, weight, bias)
            if weight is head.weight and x.ndim == 2 and len(x) > 7:
                scores[:7, 0] += 10
            return scores

        with patch("torch.nn.functional.linear", shifted):
            rows = qualify(engine, group, warm)
        for r in rows:
            if len(r["owners"]) > 1 and r["owner"] == r["owners"][0]:
                self.assertGreaterEqual(r["changed_scores"], 7)
                self.assertGreater(r["changed_ids"], 0)
                self.assertFalse(r["same_original"])
            else:
                self.assertTrue(r["same_original"])

    def test_misrouted_tree(self):
        engine, group, warm = fixture()
        forward = group.forward
        with patch.object(group, "forward", lambda key: forward(key)[::-1]), self.assertRaisesRegex(
                ArithmeticError, "routed"):
            qualify(engine, group, warm)

    def test_missing_or_inconsistent_receipts(self):
        rows = draft_receipt()
        validate(rows)
        rows[4].update(same_original=False, changed_ids=2, changed_scores=100)
        validate(rows)
        for data in (rows[:-1], rows[::-1], rows+rows[:1], None):
            with self.assertRaises(ValueError):
                validate(data)
        for index, field, value in ((0, "owner", False), (0, "owners", [False]),
                                    (0, "prefix", True), (0, "changed_scores", 1),
                                    (4, "changed_ids", 32), (4, "changed_tree_rows", -1),
                                    (4, "changed_scores", 0), (4, "same_original", True),
                                    (4, "replay_checked", 1), (4, "private_inputs", False),
                                    (4, "projection_checked", False), (4, "same_eager", False)):
            with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                changed = rows.copy()
                changed[index] = dict(rows[index], **{field: value})
                validate(changed)

    def test_stale_staging_after_prefill(self):
        for field in ("anchor", "length", "view"):
            engine, group, warm = fixture()
            owner = group.states[0]
            stage = owner.stage
            first = True

            def stale(tokens, position):
                nonlocal first
                dst = {"anchor": owner.anchor, "length": owner.length, "view": owner.views[0][:1]}[field]
                old = dst.clone()
                stage(tokens, position)
                if not first:
                    dst.copy_(old)
                first = False

            with self.subTest(field=field), patch.object(owner, "stage", stale), self.assertRaisesRegex(
                    ArithmeticError, "owner input"):
                qualify(engine, group, warm)

    def test_stale_replay(self):
        for key in ((0,), (0, 2)):
            engine, group, warm = fixture()
            graph = group.states[0].graph if len(key) == 1 else group.graphs[key][0]
            with patch.object(graph, "replay", return_value=None), self.assertRaisesRegex(ArithmeticError, "skipped"):
                qualify(engine, group, warm)

    def test_inactive_inputs_and_bindings(self):
        for field in ("raw", "anchor", "tree", "output"):
            engine, group, warm = fixture()
            target = group.states[3]
            graph = group.graphs[(0, 1)][0]
            replay = graph.replay

            def corrupt():
                replay()
                if field == "raw":
                    target.raw[0].zero_()
                elif field == "anchor":
                    target.anchor.add_(1)
                elif field == "output":
                    target.output.fill_(-1)
                else:
                    target.refiner.tree = copy(target.refiner.tree)

            with patch.object(graph, "replay", corrupt), self.assertRaisesRegex(ArithmeticError, "input|binding|singleton"):
                qualify(engine, group, warm)

    def test_capture_alias_and_missing_group(self):
        engine, group, warm = fixture()
        group.graphs[(0, 1)][1][0][1].parent = group.states[0].refiner.tree.parent
        with self.assertRaisesRegex(ValueError, "share output"):
            qualify(engine, group, warm)
        del group.graphs[(0, 1)]
        with self.assertRaisesRegex(ValueError, "Capture every"):
            qualify(engine, group, warm)

    def test_reordered_projection(self):
        engine, group, warm = fixture()
        head = group.states[0].head
        linear = head.forward
        with patch.object(head, "forward", lambda x: linear(x).flip(-2)), self.assertRaisesRegex(
                ArithmeticError, "projection"):
            qualify(engine, group, warm)
        self.assertFalse(head._forward_hooks)
