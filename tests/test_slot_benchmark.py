"""Keep the four-slot queue comparable to native and ordinary generation."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from test_paired_decode import Bank, Engine, Script
from test_paired_native import row
from test_slot_decode import ShortTree
from test_stream_benchmark import example
from training.reuse import slot_decode as slots
from training.reuse import stream_benchmark as s


def data(n=8):
    return dict(example(n), active_limit=4, controls=list(s.SLOT_ARMS))


def runtime():
    engine = Engine()
    engine.banks.extend([Bank(), Bank()])
    drafts = {None: (None,)*4, slots.WIDE: tuple(Script(63) for _ in range(4)),
              slots.SHORT: tuple(ShortTree(31) for _ in range(4)),
              "graph-15": tuple(Script(15) for _ in range(4))}
    return engine, drafts


class Slots(TestCase):
    @patch("training.reuse.stream_benchmark.requests", return_value={})
    def test_each_order_sees_every_method_twice(self, _):
        for n in (8, 30):
            p = s.panel(None, None, n, "dspine-width", True, limit=4)
            self.assertEqual((p["active_limit"], p["controls"]), (4, list(s.SLOT_ARMS)))
            keys = list(s.sequence(data(n), "controlled", None))
            self.assertEqual(len(keys), 36)
            for side in p["orders"]:
                a, b = [[m for rep, d, _, m in keys if d == side and rep == i] for i in (0, 1)]
                self.assertEqual(set(a), set(s.SLOT_ARMS))
                self.assertEqual(a, b[::-1])
        for limit in (1, 3, 4., None):
            with self.assertRaises(ValueError):
                s.panel(None, None, 8, "width", False, limit=limit)

    def test_repeated_prompts_across_two_waves(self):
        checks = {k: s.warm_queue(["a", "b"], 4) for k in s.SLOT_ARMS}
        checks["transformers/four"] = s.warm_queue(["x", "y"], 4)
        s.verify_warm(checks, 4)
        for j in (0, 2, 4, 7):
            original = checks["slots/tree4"].copy()
            checks["slots/tree4"][j] = "c"
            with self.assertRaises(ValueError):
                s.verify_warm(checks, 4)
            checks["slots/tree4"] = original

    @patch("torch.cuda.synchronize")
    def test_host_receives_every_controlled_answer(self, _):
        for n in (8, 30):
            p = data(n)
            engine, drafts = runtime()
            prompts = [torch.tensor([ids]) for ids in p["inputs"]]
            for method in s.SLOT_ARMS[1:]:
                key = (0, "forward", 0, method)
                result = s.measure(engine, drafts, method, prompts, 35, {32}, audit=True)
                r = s.record(p, key, *result)
                self.assertEqual(r["endpoint"], "host_tokens")
                self.assertEqual(r["ids"], [list(range(ids[-1]+1, 33)) for ids in p["inputs"]])
                slots.verify(r["ids"], r["details"], method.split("/")[1], 35, {32})
                with self.assertRaises(ValueError):
                    s.record(example(n), key, *result)

    @patch("torch.cuda.synchronize")
    def test_short_final_batch_has_one_return_time(self, _):
        p = data(30)
        sizes = []
        def answer(ids, **kwargs):
            sizes.append(len(ids))
            return torch.cat([ids, ids.new_full((len(ids), 1), 32)], 1)
        engine = NS(target=NS(generate=answer))
        prompts = [torch.tensor([ids]) for ids in p["inputs"]]
        name = s.SLOT_ARMS[0]
        result = s.measure(engine, {}, name, prompts, 35, {32})
        self.assertEqual(sizes, [4]*7+[2])
        key = 0, "forward", 0, name
        row = s.record(p, key, *result)
        self.assertEqual(row["endpoint"], "batch_return")
        self.assertEqual(len(row["finishes"]), 30)
        row["finishes"][-1] *= .9
        with self.assertRaises(ValueError):
            s.record(p, key, *result)

    @patch("torch.cuda.synchronize")
    def test_native_process_uses_four_and_submits_all_at_once(self, _):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        p = dict(data(), paths={}, warm=[[7], [8]])
        native = NS(name="target", engine=Mock(), close=Mock())
        native.engine.generate.side_effect = lambda input_ids, **k: [row(len(q), [32]) for q in input_ids]
        with (TemporaryDirectory() as tmp, patch.object(s, "begin", return_value=(p, Path(tmp), {})),
              patch.object(s, "Sglang", return_value=native) as ctor, patch.object(s, "finish") as end):
            s.native(NS(method="sglang/target", phase=0))
        self.assertIs(ctor.call_args.kwargs["two_slots"], False)
        calls = [c.kwargs["input_ids"] for c in native.engine.generate.call_args_list]
        self.assertEqual(calls, [s.warm_queue(p["warm"], 4), p["inputs"], p["inputs"][::-1]])
        self.assertEqual(len(end.call_args.args[-1]), 8)
        native.close.assert_called_once()
