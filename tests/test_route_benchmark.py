from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_native_score import fixture
from test_temperature import Target, Toy, bridge
from training.reuse.adaptive_depth import AdaptiveDepth, LONG, POLICY, SHORT, schedule
from training.reuse.artifacts import digest
from training.reuse.graphdraft import GraphTree
from training.reuse.native_score import collect, draws, expected_checks, pairs, summary
from training.reuse.route_benchmark import (FORCED, FIXED, check_switch, evidence, validate_checks,
                                             validate_records)
from training.reuse.temperature import check_scores


class TestRouteBenchmark(unittest.TestCase):
    @torch.inference_mode()
    def test_separate_copy_against_shared_bank(self):
        torch.manual_seed(7)
        net = Target(Toy().eval())
        weights = net.model, bridge(net.model)
        cap = 268
        adaptive = AdaptiveDepth(weights, net, cap, capture=False)
        controls = {d: GraphTree(weights, "dspine", key, net, cap) for d, key in [(15, SHORT), (23, LONG)]}
        checks = dict(adaptive_prefixes=[63, 2047], adaptive_switch=[])
        for n in (63, 7):
            x = torch.randint(0, 41, (1, n+sum(FORCED)+1))
            depths = check_switch(adaptive, controls, x, net(x).hidden_states, n)
            self.assertEqual(depths, [15, 23, 23, 15, 15, 23, 23, 15])
            checks["adaptive_switch"].append(dict(prefix=n, depths=depths))
        validate_checks(checks)
        adaptive.small.bank = controls[15].bank
        with self.assertRaises(ValueError):
            check_switch(adaptive, controls, x, net(x).hidden_states, n)
        checks["adaptive_switch"][0]["depths"][2] = 15
        with self.assertRaises(ValueError):
            validate_checks(checks)
        methods = {("dspine", p): (net, GraphTree(weights, "dspine", p, net, cap)) for p in FIXED}
        warm = [(i, torch.randint(0, 41, (1, n))) for i, n in enumerate([12, 37])]
        tested = check_scores(methods, warm, paired_subset=True)
        self.assertTrue(tested)
        self.assertEqual({(t["key"], t["policy"], t["warm"]) for t in tested}, expected_checks("adaptive"))

    def test_exact_trajectory_and_native_pairs(self):
        for profile in ("adaptive", "dspine-adaptive"):
            with TemporaryDirectory() as d:
                path = Path(d)
                data = fixture(path, profile)
                records, _ = collect(path, data)
                totals, metrics = summary(records, data, lambda i, ids: "correct")
                self.assertEqual(len(totals), 8 if profile == "adaptive" else 10)
                name = "dspine/"+POLICY
                baselines = {x["reference"] for x in pairs(metrics, draws(4), True) if x["method"] == name}
                self.assertTrue({"target/serial", "transformers/generate", "dspine/graph-15",
                                 "dspine/"+SHORT, "dspine/"+LONG} <= baselines)
                self.assertEqual("sglang/dspine" in baselines, profile == "dspine-adaptive")
                row = records[name][0, 0]
                for values in [dict(depths=[23]), dict(advances=[2]), dict(trace="a"*64), dict(ids=[4, 9])]:
                    with patch.dict(row, values), self.assertRaises(ValueError):
                        validate_records(records, 4)
                for rep in (0, 1):
                    records[name][rep, 0].update(accepted=1, trace=digest([[31, 1, 1, 0]]))
                validate_records(records, 4)

    def test_immediate_eos_discards_previous_switches(self):
        draft = SimpleNamespace(depths=schedule(FORCED))
        self.assertEqual(evidence(POLICY, draft, []), {"advances": [], "depths": []})
        with self.assertRaises(ValueError):
            evidence(POLICY, draft, [[31, 0, 1, 0]])
        self.assertEqual(evidence(SHORT, draft, []), {})
