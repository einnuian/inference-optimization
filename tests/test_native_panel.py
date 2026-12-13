"""Native baselines, prefix eligibility, and EOS accounting for paired decoding."""
from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.graphdraft import GraphDraft, pattern_for
from training.reuse.native_engine import sgl_options, sgl_usage
from training.reuse.native_panel import PROFILES, controlled_methods, engines, make_record, validate_ids
from training.reuse.temperature import check_scores

try:
    from test_graphdraft import Toy
except ImportError:
    from .test_graphdraft import Toy


class NativePanelTests(unittest.TestCase):
    def test_followup_keeps_original_indices_and_grades(self):
        from training.reuse.math_panel import Item
        from training.reuse.native_panel import question_block
        items = [Item(i, [i+1], str(i+10)) for i in range(32)]
        pilot = question_block(items, 8)
        other = question_block(items, 24)
        self.assertEqual(pilot+other, items)
        self.assertEqual([x.gold for x in other], list(map(str, range(18, 42))))
        self.assertEqual([x.ids for x in other], [[j] for j in range(9, 33)])
        for n in (4, 8, 16, 32):
            self.assertEqual(question_block(items, n), items[:n])
        for invalid in (items[:24], items[8:]+items[:8], items[:31]+[items[0]]):
            with self.assertRaises(ValueError):
                question_block(invalid, 24)
        with self.assertRaises(ValueError):
            question_block(items, 20)

    def test_baselines(self):
        for profile in PROFILES:
            official = engines(profile)
            controlled = controlled_methods(profile)
            self.assertEqual(len(set(controlled)), len(controlled))
            if profile == "serving":
                self.assertFalse(controlled)
                self.assertTrue({"vllm/target", "vllm/dspark", "vllm/dspark-open-11"} <= set(official))
                continue
            self.assertIn(("target", "serial"), controlled)
            if profile in ("depth", "dspine-depth"):
                expected = [] if profile == "depth" else ["sglang/target", "sglang/dspine"]
                self.assertEqual(official, expected)
                self.assertEqual(len(controlled), 12)
                self.assertIn(("dspine", "graph-15"), controlled)
                self.assertIn(("dspine", "graph-tree-best31-flex-shared"), controlled)
                continue
            if profile in ("cache", "dspine-cache"):
                expected = [] if profile == "cache" else ["sglang/target", "sglang/dspine"]
                self.assertEqual(official, expected)
                for key in ("dspine", "dspine-cache"):
                    self.assertIn((key, "graph-15"), controlled)
                    self.assertIn((key, "graph-tree-best31-flex-shared"), controlled)
                    self.assertIn((key, "graph-tree-best31-t20-flex-shared"), controlled)
                self.assertIn(("target-cache", "serial"), controlled)
                self.assertEqual(len(controlled), 8)
                continue
            self.assertIn(("transformers", "generate"), controlled)
            if profile in ("width", "dspine-width"):
                from training.reuse.width_benchmark import ARMS
                expected = [] if profile == "width" else ["sglang/target", "sglang/dspine"]
                self.assertEqual(official, expected)
                self.assertEqual(len(controlled), 11)
                for label in ARMS:
                    self.assertIn(("dspine", label), controlled)
                continue
            if profile in ("forecast", "dspine-forecast"):
                from training.reuse.forecast_benchmark import FIXED, POLICIES
                expected = [] if profile == "forecast" else ["sglang/target", "sglang/dspine"]
                self.assertEqual(official, expected)
                self.assertEqual(len(controlled), 17)
                for label in (*FIXED, *POLICIES):
                    self.assertIn(("dspine", label), controlled)
                self.assertIn(("dspine", "graph-15"), controlled)
                self.assertIn(("dspine", "graph-tree-best31-d23-flex-shared"), controlled)
                continue
            if profile in ("adaptive", "dspine-adaptive"):
                from training.reuse.adaptive_depth import POLICY, SHORT, LONG
                from training.reuse.route_benchmark import DEEP
                expected = [] if profile == "adaptive" else ["sglang/target", "sglang/dspine"]
                self.assertEqual(official, expected)
                self.assertEqual(len(controlled), 8)
                for label in (POLICY, SHORT, LONG, DEEP, "graph-15"):
                    self.assertIn(("dspine", label), controlled)
                continue
            if profile in ("compact", "fold", "scores") or profile.startswith("retrieval-"):
                self.assertEqual(official, [])
                self.assertIn(("compact", "native"), controlled)
                self.assertIn(("compact", "fresh"), controlled)
                self.assertIn(("compact", "graph-7"), controlled)
                continue
            if profile != "dspark":
                self.assertIn("sglang/dspine", official)
                self.assertIn("sglang/target", official)
                self.assertIn(("dspine", "graph-15"), controlled)
            if profile != "dspine":
                self.assertIn("vllm/dspark", official)
                self.assertIn("vllm/target", official)
                self.assertIn(("deepspec", "dspark"), controlled)
                self.assertIn(("dspark", "graph-7"), controlled)

    def test_truncate_only_after_eleven_predictions(self):
        torch.manual_seed(2)
        m = Toy().eval()
        ids = torch.tensor([[8, 4, 3, 6]])
        y = NS(hidden_states=[torch.randn(1, 3, 16) for _ in range(4)])
        output = []
        for p in ("graph-11", "graph-11-first7"):
            graph = GraphDraft(m, "dspark", p, None, 64)
            graph.begin(ids, y, None, 3)
            output.append(graph.propose(ids, 3)[0].ids)
            self.assertEqual(m.logits.shape, (1, 11, 41))
        self.assertEqual(output[1].shape, (1, 7))
        self.assertTrue(torch.equal(output[0][:, :7], output[1]))
        stair = pattern_for("dspark", "graph-11-first7", "cpu")
        self.assertTrue(stair[:, :7].all())
        self.assertFalse(stair[:7, 7:].any())
        self.assertTrue(pattern_for("dspark", "graph-open-11", "cpu").all())

    def test_native_configuration_and_activity(self):
        paths = {"target": "frozen", "dspine": "native"}
        a, b = (sgl_options(k, paths) for k in paths)
        self.assertEqual({k: b[k] for k in a}, a)
        self.assertFalse(any(k.startswith("speculative_") for k in a))
        self.assertTrue(a["disable_radix_cache"])
        self.assertEqual(b["speculative_num_draft_tokens"], 16)
        counts = dict(spec_verify_ct=2, spec_num_proposed_drafts=30, spec_num_correct_drafts=12)
        self.assertEqual(sgl_usage(counts, 15, "dspine")["rounds"], 2)
        self.assertEqual(sgl_usage({}, 15, "target")["rounds"], 0)
        for meta, name in [({}, "dspine"), (counts, "target"), (counts | dict(spec_verify_ct=1), "dspine")]:
            with self.assertRaises(ValueError):
                sgl_usage(meta, 15, name)

    def test_stop_and_time(self):
        validate_ids([1, 2, 3], 3, [8])
        validate_ids([1, 8], 3, [8])
        for ids in ([], [1, 8, 2], [False, 8], [2, -1, 8], [1], [1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                validate_ids(ids, 3, [8])
        for s in (0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                make_record("x", 0, 0, 0, s, [8], dict(cap=3, eos=[8], inputs=[[1]]))

    def test_paired_subset_requires_unmodified_tree(self):
        methods = {("dspine", "graph-tree-best31-t20-flex-shared"): (None, None)}
        with self.assertRaisesRegex(ValueError, "unit-temperature"):
            check_scores(methods, [], paired_subset=True)
