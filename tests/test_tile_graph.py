"""Exercise Golem graph selection, cache poisoning and audited warmup on CPU."""

from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from test_packet_decode import Script, system
from test_paired_decode import Bank
from training.reuse import packet_checks, tile_graph as graph
from training.reuse.paired_qwen import PairedQwen


def projections():
    return [[name, n, *weight] for name, weight in zip(packet_checks.PRODUCTS, graph.WEIGHTS, strict=True)
            for n in (65, 96, 128)]


class CpuGraphs(PairedQwen):
    def __init__(self, target, capacity, *, fixed, owners, row_limit):
        self.target, self.capacity = target, capacity
        self.row_limit, self.fixed = row_limit, fixed
        self.banks = [Bank() for _ in range(owners)]
        for bank in self.banks:
            bank.all_pos = torch.arange(capacity)
            bank.storage = torch.zeros(1, capacity, 1)
            bank.linear = target.linear
        self.graphs = {}

    def capture(self, blocks):
        key = self.key(blocks, len(self.banks), self.row_limit)
        self.graphs[key] = self.banks[0].linear

    def verify(self, blocks):
        key = self.key(blocks, len(self.banks), self.row_limit)
        self.graphs[key](key)
        outputs = []
        for b in blocks:
            cache = self.banks[b.owner].storage
            if int(b.slots[0]) == packet_checks.LENGTHS[b.owner]:
                if not cache[:, b.slots].isnan().all():
                    raise AssertionError("A stale cache write survived")
            cache[0, b.slots, 0] = b.tokens[0].float()
            outputs.append(NS(logits=torch.nn.functional.one_hot((b.tokens+1) % 64, 64),
                              hidden_states=(b.tokens, b.tokens[..., None])))
        return outputs


class TileGraph(TestCase):
    def test_prepare_and_revalidate(self):
        target = NS(linear=Mock())
        _, warm = system()
        warm = [x[:, -1:] for x in warm]
        data = {"paths": {"dspine": "released/revision"}}
        drafts = [Script(31) for _ in warm]
        for d in drafts:
            d.capture = Mock()
        inputs = []

        def products_for(engine):
            inputs.append((engine, torch.rand(4)))
            return projections()

        with (patch.dict("sys.modules", {"training.reuse.matmul": target}),
              patch.object(graph, "PairedQwen", CpuGraphs),
              patch.object(graph, "load_rival", return_value=("parts", "revision")),
              patch.object(graph, "GraphTree", side_effect=drafts) as constructor,
              patch.object(packet_checks, "products", side_effect=products_for)):
            engines, states, checks = graph.prepare("root", data, target, warm, {32})
        self.assertEqual(states, drafts)
        self.assertEqual(constructor.call_count, 4)
        constructor.assert_called_with("parts", "dspine", graph.DEEP, target, graph.CAPACITY)
        for draft in drafts:
            draft.capture.assert_called_once_with()
        base, other = engines.values()
        self.assertEqual([engine for engine, _ in inputs], [base, other])
        self.assertTrue(torch.equal(inputs[0][1], inputs[1][1]))
        self.assertEqual(set(base.graphs) - set(other.graphs), {((0, 1, False),)})
        self.assertEqual(len(other.graphs), 15)
        self.assertEqual(len(checks["groups"]["interleaved"]), 28)
        for left, right in zip(base.banks, other.banks, strict=True):
            self.assertIsNot(left, right)
            self.assertIs(left.storage, right.storage)
            self.assertIs(left.linear, target.linear)
            self.assertIs(right.linear.func, target.linear)
            self.assertEqual(right.linear.keywords, {"interleave": True})
        for key, fn in other.graphs.items():
            self.assertIs(base.graphs[key], target.linear)
            self.assertIs(fn, target.linear if len(key) <= 2 else other.banks[0].linear)
        saved = deepcopy(checks)
        graph.validate(checks)
        self.assertEqual(saved, checks)
        for field in ("groups", "products"):
            for name in graph.VARIANTS:
                broken = deepcopy(checks)
                broken[field][name].reverse()
                with self.assertRaises(ValueError):
                    graph.validate(broken)
        for field in ("identical_cache", "identical_logits", "identical_decisions", "first_changed_state"):
            broken = deepcopy(checks)
            broken["groups"]["interleaved"][-1][field] = 0
            with self.assertRaises(ArithmeticError):
                graph.validate(broken)
        for field in ("ids", "path"):
            broken = deepcopy(checks)
            broken["warm"]["baseline"][field] = "a"*64
            with self.assertRaises(ValueError):
                graph.validate(broken)
        checks["warm"]["serial"] = "b"*64
        with self.assertRaises(ValueError):
            graph.validate(checks)

    def test_warmup_rejects_changed_tokens_or_audit(self):
        engines = dict.fromkeys(graph.VARIANTS)
        for changed in [([2], []), ([1], [[31, 0, 1]])]:
            results = [([([1], [])], 0)]*4 + [([([1], [])]*4, 0), ([changed]*4, 0)]
            with patch.object(graph, "generate", side_effect=results), self.assertRaises(ArithmeticError):
                graph._warmup(engines, [None]*4, [None]*4, set())
