"""Check setup, warm and request allocation boundaries without a live accelerator."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from test_compact import TOY
from test_score_benchmark import ModelWithLast
from training.reuse import score_deploy as bench
from training.reuse.compact import Compact
from training.reuse.compact_graph import CapturedCompact
from training.reuse.score_memory import ScoreMemory


class Counter:
    def __init__(self):
        self.sync = self.peak = self.resets = self.value = 0

    def synchronize(self):
        self.sync += 1

    def reset_peak_memory_stats(self):
        self.resets += 1
        self.peak = self.value

    def max_memory_allocated(self):
        return self.peak

    def memory_allocated(self):
        return self.value

    def max_memory_reserved(self):
        return self.peak+4

    def empty_cache(self):
        self.value = 20


class Draft:
    pass


class DeployTests(unittest.TestCase):
    def test_order_reversal_pairs_and_controls(self):
        rows = list(bench.schedule())
        self.assertEqual(len(rows), 27*4)
        self.assertEqual(rows, list(bench.schedule()))
        orders = [[m for r, j, m in rows if r == i] for i in range(4)]
        self.assertNotEqual(orders[0], orders[2])
        for i, seq in enumerate(orders):
            self.assertEqual(set(seq), set(bench.METHODS))
            self.assertEqual(seq, orders[i ^ 1][::-1])
            self.assertEqual(bench.order(i), bench.order(i ^ 1)[::-1])
            for name, p in seq:
                if name in bench.DIRECT:
                    a = seq.index((bench.DIRECT[name], p))
                    b = seq.index((name, p))
                    self.assertEqual(b-a, (1, -1, -1, 1)[i])

    def test_explicit_sync_on_both_sides(self):
        c = Counter()
        self.assertEqual(bench.measure(lambda: c.sync, c, lambda: c.sync+1), (1, 1))
        self.assertEqual(c.sync, 2)

    @torch.inference_mode()
    def test_isolated_graph_owns_one_transferred_model_and_one_buffer(self):
        net = ModelWithLast().eval().bfloat16()
        decoder = deepcopy(net)
        cpu = {"compact": Compact(TOY), "scores": ScoreMemory("scores", TOY)}
        for model in cpu.values():
            model.eval().requires_grad_(False).bfloat16()
        moved = []

        def transfer(model):
            moved.append(model)
            return model

        with patch.object(CapturedCompact, "capture") as capture:
            for name in (bench.REUSE, bench.FOLDED):
                for p in bench.GRAPH:
                    (target, draft), note = bench.build((name, p), cpu, decoder, net,
                                                        cuda=Counter(), move=transfer)
                    self.assertIs(target, decoder)
                    self.assertIs(draft.model, moved[-1])
                    self.assertIsNot(draft.model, cpu[bench.SOURCES[name]])
                    self.assertEqual(note["projection_bytes"], 2*TOY.width*TOY.vocab)
                    self.assertEqual(note["history_bytes"], (2*TOY.vocab+20)*TOY.window
                                     if name == bench.REUSE else 0)
            self.assertEqual(capture.call_count, 4)
            self.assertEqual(len(moved), 4)
        for k, p in (("target", "serial"), ("target", "hf"), ("transformers", "generate")):
            (engine, draft), times = bench.build((k, p), {}, decoder, net)
            self.assertIs(engine, decoder if p == "serial" else net)
            self.assertIsNone(draft)
            self.assertFalse(any(times.values()))

    def test_warmup_peak_excluded_from_full_answer_peak(self):
        cuda = Counter()
        data = dict(cap=100, eos=[1], inputs=[[i] for i in range(8)])

        def initialize(*a, **kw):
            cuda.value = 40
            cuda.peak = 80
            return (None, Draft()), {}

        def example(method, engine, draft, prompt, cap, eos, *, audit):
            cuda.value = 46
            cuda.peak = max(cuda.peak, 130 if audit else 90)
            return dict(ids=[2, 1], seconds=.5, rounds=1, accepted=0, events=[])

        with patch.object(bench, "build", new=initialize), patch.object(bench, "infer", new=example):
            info, rows = bench.block(1, 3, ("compact", "fresh"), {}, None, None,
                                     ["a", "b"], list(range(8)), data, cuda=cuda)
        self.assertEqual(cuda.resets, 2)
        self.assertEqual([info[k+"_bytes"] for k in ("base", "ready", "setup_peak", "warm_peak",
                         "resident", "request_peak", "request_reserved", "released")],
                         [20, 40, 80, 130, 46, 90, 94, 20])
        self.assertEqual([r["index"] for r in rows], list(reversed(range(8))))
