import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from training.reuse.serving import (ENGINES, METRICS, call, check_usage, comparison, counters,
                                    options, plan)


class TestServing(unittest.TestCase):
    def test_pinned_options(self):
        plain = options("target", "qwen", None)
        self.assertFalse(plain["enable_prefix_caching"])
        self.assertFalse(plain["async_scheduling"])
        self.assertEqual(plain["max_num_seqs"], 4)
        for name, method, width in [("dflash-author", "dflash", 15), ("dspark", "dspark", 7)]:
            other = options(name, "qwen", "weights")
            spec = other.pop("speculative_config")
            self.assertEqual(spec["num_speculative_tokens"], width)
            self.assertEqual(spec["method"], method)
            self.assertEqual(other, plain)
        with self.assertRaises(ValueError):
            options("target", "qwen", "wrong")

    def test_host_metrics(self):
        def metrics():
            for key, value in zip(METRICS, [4, 28, 10]):
                yield NS(name="vllm:spec_decode_"+key, value=value)
            yield NS(name="vllm:spec_decode_num_accepted_tokens_per_pos", values=[2, 1])
        values = counters(NS(get_metrics=metrics))
        empty = counters(NS(get_metrics=lambda: []))
        self.assertEqual(check_usage(empty, values, 7)["num_draft_tokens"], 28)
        self.assertEqual(check_usage(empty, empty, 0)["num_drafts"], 0)
        for start, end, width in [(values, empty, 7), (empty, values, 6),
                                  (empty, empty, 7), (empty, values, 0)]:
            with self.assertRaises(ValueError):
                check_usage(start, end, width)

    def test_pairing(self):
        for n in [4, 8, 16, 32]:
            for b in (1, 4):
                forward = plan(n, 0, b)
                backward = plan(n, 1, b)
                self.assertEqual(sum(forward, []), list(range(n)))
                self.assertEqual(forward, [g[::-1] for g in reversed(backward)])
        with self.assertRaises(ValueError):
            plan(2, 1, 4)

    @patch("torch.cuda.synchronize")
    def test_stop_and_batch_order(self, sync):
        items = [NS(prompt_token_ids=[src], outputs=[NS(token_ids=[7, 3])],
                    request_id=str(src), finished=True) for src in [1, 2]]
        engine = NS(generate=lambda *a, **kw: items)
        ids, seconds = call(engine, [[1], [2]], None, {3}, 3)
        self.assertEqual(ids, [[7, 3], [7, 3]])
        self.assertGreater(seconds, 0)
        self.assertEqual(sync.call_count, 2)
        with self.assertRaises(ValueError):
            call(engine, [[2], [1]], None, {3}, 3)
        with self.assertRaises(ValueError):
            call(engine, [[1], [2]], None, {7}, 3)

    def test_reject_device_drift(self):
        records = {}
        for method, (_, width) in ENGINES.items():
            records[method] = dict(identity={"gpu": 1}, method=method, width=width, checks=dict(
                input_digest="a", single=[11, 12], four=[1, 2, 3, 4], usage={}))
        records["dspark"]["checks"]["single"][1] = 15
        with patch("training.reuse.serving.read", side_effect=lambda p: records[p.parent.name]):
            self.assertEqual(comparison(Path("root"))["dspark"]["single"], 1)
            records["dspark"]["identity"]["gpu"] = 2
            with self.assertRaises(ValueError):
                comparison(Path("root"))
