"""Verify queue order, admission clocks and parity checks before GPU dispatch."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from test_paired_decode import Engine
from test_paired_native import row
from test_stream_decode import init
from training.reuse.paired_native import call
from training.reuse.paired_decode import POLICIES
from training.reuse.stream_benchmark import ARMS, indices, measure, panel, record, sequence, verify_warm


def example(n=8):
    inputs = [[i, x] for i, x in enumerate(([31, 2, 10, 30, 8, 31, 5, 13]*4)[:n])]
    return dict(labels=list(map(str, range(n))), count=n, orders=["forward", "reverse"],
                cap=35, eos=[32], inputs=inputs, controls=list(ARMS), active_limit=2, admission="ready")


class BenchmarkTests(TestCase):
    def test_counterbalance_each_direction(self):
        data = example()
        keys = list(sequence(data, "controlled", None))
        self.assertEqual(len(keys), 4*len(ARMS))
        for direction in data["orders"]:
            first, second = [[m for rep, d, _, m in keys if rep == r and d == direction]
                             for r in (0, 1)]
            self.assertEqual(set(first), set(ARMS))
            self.assertEqual(first, second[::-1])
        self.assertEqual(indices(8, "reverse"), list(range(8))[::-1])
        self.assertEqual([k[1] for k in sequence(data, "sglang/dspine", 1)], ["reverse", "forward"])
        for key in (("controlled", 1), ("sglang/target", None), ("other", 0)):
            with self.assertRaises(ValueError):
                list(sequence(data, *key))

    @patch("training.reuse.stream_benchmark.requests", return_value={})
    def test_only_the_two_development_panels(self, _):
        for n in (8, 30):
            p = panel(None, None, n, "dspine-width", True)
            self.assertEqual((p["active_limit"], p["controls"]), (2, list(ARMS)))
        for args in ((24, "width", False), (8, "width", True), (8, "dspine-width", False)):
            with self.assertRaises(ValueError):
                panel(None, None, *args)

    @patch("torch.cuda.synchronize")
    def test_synchronous_pair_return(self, _):
        data = example()
        prompts = [torch.tensor([p]) for p in data["inputs"]]
        def answer(ids, **kwargs):
            return torch.cat([ids, ids.new_full((len(ids), 1), 32)], 1)
        engine = NS(target=NS(generate=answer))
        measured = measure(engine, {}, ARMS[0], prompts, data["cap"], set(data["eos"]))
        result = record(data, (0, "forward", 0, ARMS[0]), *measured)
        self.assertEqual(result["endpoint"], "pair_return")
        result["finishes"][1] /= 2.
        with self.assertRaises(ValueError):
            record(data, (0, "forward", 0, ARMS[0]), *measured)

    @patch("torch.cuda.synchronize")
    def test_full_controlled_stream_records(self, _):
        data = example()
        prompts = [torch.tensor([p]) for p in data["inputs"]]
        for name in ARMS[1:]:
            mode, policy = name.split("/")
            measured = measure(Engine(), {POLICIES[policy]: init(policy)}, name,
                               prompts, data["cap"], set(data["eos"]), audit=True)
            result = record(data, (0, "forward", 0, name), *measured)
            self.assertEqual(result["endpoint"], "host_tokens")
            self.assertTrue(all(i[-1] == 32 for i in result["ids"]))
            self.assertEqual(len(result["finishes"]), 8)
            with self.assertRaises(ValueError):
                record(data, (0, "forward", 0, name), *measured[:3], [float("nan")]*8)

    @patch("torch.cuda.synchronize")
    def test_synchronous_queue_return(self, _):
        native = NS(name="target", engine=Mock())
        for n in (8, 30):
            data = example(n)
            native.engine.generate.return_value = [row(2, [32]) for _ in range(n)]
            result = call(native, data["inputs"], 35, [32], queue=True)
            key = 0, "forward", 0, "sglang/target"
            r = record(data, key, *result, [result[0]]*n)
            self.assertEqual(r["endpoint"], "queue_return")
            with self.assertRaises(ValueError):
                record(data, key, *result, [result[0]/2]*n)

    def test_repeated_prompts_guard_cache_ownership(self):
        checks = {k: ["a", "b", "b", "a"] for k in ARMS}
        verify_warm(checks)
        for changed in (["a", "b", "b", "c"], ["a", "b"], ["a", "x", "x", "a"]):
            with self.assertRaises(ValueError):
                verify_warm({**checks, "refill/depth31": changed})
