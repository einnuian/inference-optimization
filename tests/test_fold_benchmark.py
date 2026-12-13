"""Require paired readout, native, ordinary-generation and memory controls."""
from copy import deepcopy
import unittest

import torch

from training.reuse.artifacts import digest
from training.reuse.compact import Compact
from training.reuse.fold_benchmark import (CHAIN, PAIRS, TREE, methods, prepare,
                                           validate_checks, validate_records)
from training.reuse.history_benchmark import CHECKPOINT
from training.reuse.joint import check_adapters
from training.reuse.native_panel import controlled_methods
from training.reuse.native_score import reference, validate_run

try:
    from test_compact import TOY
    from test_history_benchmark import Model
except ImportError:
    from .test_compact import TOY
    from .test_history_benchmark import Model


class FoldBenchmarkTest(unittest.TestCase):
    @torch.inference_mode()
    def test_runtime_pairs_and_history(self):
        torch.manual_seed(915)
        net, target = Model().eval(), Model().eval()
        net.load_state_dict(target.state_dict())
        model = Compact(TOY).eval().requires_grad_(False)
        warm = [("a", torch.tensor([[2, 1, 4, 1, 3]])), ("b", torch.tensor([[1, 2]]))]
        runtimes, report = prepare(model, target, net, warm, capture=False)
        self.assertEqual(list(runtimes), methods())
        self.assertEqual(controlled_methods("fold"),
                         [("target", "serial"), ("target", "hf"), *methods(), ("transformers", "generate")])
        self.assertIs(runtimes["compact", "native"][0], net)
        self.assertEqual(reference("compact/native"), "target/hf")
        self.assertEqual(reference("compact-folded/"+CHAIN), "target/serial")
        self.assertIs(runtimes["compact-folded", CHAIN][1].readout,
                      runtimes["compact-folded", TREE][1].readout)
        self.assertIsNone(runtimes["compact", CHAIN][1].readout)
        for sample in report["samples"]:
            self.assertLess(sample["max_error"], 1e-5)
            self.assertEqual(sample["slots_same"], 7)
            sample["isolated_ms"] = dict(direct=[.5]*PAIRS, folded=[.4]*PAIRS)
        validate_checks(report, TOY, itemsize=4)
        check_adapters(runtimes, warm)
        report["samples"][0]["isolated_ms"]["folded"].pop()
        with self.assertRaises(ValueError):
            validate_checks(report, TOY, itemsize=4)

    def test_setup_and_baselines_are_required(self):
        names = controlled_methods("fold")
        sample = dict(first_same=1, chain_same=0, slots_same=6, common_paths=15,
                      max_error=.5, mean_error=.02, isolated_ms=dict(direct=[1.]*PAIRS, folded=[.4]*PAIRS))
        data = dict(profile="fold", compact=CHECKPOINT, paths={"target":"/frozen/qwen"})
        info = dict(method="controlled", requests=digest(data), target="qwen", weights={"compact": CHECKPOINT})
        checks = dict(outputs={"/".join(n):["a", "b"] for n in names}, widths=[1, 2], routes=[1]*8,
                      attention32=[1], truncation=[], temperature=[], folding=dict(
                          folded_bytes=151936*1024*2, prep_seconds=.1, samples=[sample, deepcopy(sample)]))
        checks["outputs"]["compact/native"] = ["c", "d"]
        validate_run(data, "controlled", info, checks)
        for key in ("prep_seconds", "folded_bytes"):
            bad = deepcopy(checks)
            bad["folding"][key] = 0
            with self.assertRaises(ValueError):
                validate_run(data, "controlled", info, bad)
        checks["outputs"].pop("target/hf")
        with self.assertRaises(ValueError):
            validate_run(data, "controlled", info, checks)

    def test_controlled_targets_and_repeatable_traces(self):
        records = {"/".join(name): {(rep, 0): dict(ids=[1, 2], trace="a"*64, accepted=1, rounds=1)
                                   for rep in (0, 1)} for name in controlled_methods("fold")}
        records["compact/native"][0, 0]["ids"] = [0]
        for repeat in (0, 1):
            records["compact-folded/"+TREE][repeat, 0]["trace"] = "b"*64
        validate_records(records, 1)
        for label, k, bad in (("target/serial", "ids", [2]), ("compact/fresh", "trace", "x"),
                              ("compact-folded/"+TREE, "accepted", 0),
                              ("compact-folded/"+CHAIN, "ids", [3])):
            copy = deepcopy(records)
            copy[label][1, 0][k] = bad
            with self.assertRaises(ValueError):
                validate_records(copy, 1)
