"""Check baseline pairing, capacity, nested paths and trace reconstruction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from test_native_score import fixture
from test_temperature import Target, Toy, bridge
from training.reuse.artifacts import digest
from training.reuse.graphdraft import prepare, WIDE_SPINE
from training.reuse.native_score import collect, draws, expected_checks, pairs, summary
from training.reuse.order_check import sample_paths
from training.reuse.temperature import check_scores
from training.reuse.width_benchmark import (ARMS, SETUPS, check_events, check_grids,
                                             validate_checks, validate_records)


class WidthTests(unittest.TestCase):
    @torch.inference_mode()
    def test_fixed_grids_on_both_prompts_and_all_depths(self):
        torch.manual_seed(109)
        target = Target(Toy().eval())
        weights = target.model, bridge(target.model)
        drafts = prepare(weights, "dspine", ARMS, target, capture=False)
        methods = {("dspine", name): (target, draft) for name, draft in drafts.items()}
        warm = [(i, torch.randint(0, 41, (1, n))) for i, n in enumerate((11, 29))]
        grids = check_grids(methods, warm)
        self.assertEqual(len(grids), 16)
        self.assertEqual({tuple(r[2:4]) for r in grids},
                         {(15, 31), (23, 31), (23, 47), (23, 63), (31, 31), (31, 47), (31, 63)})
        checks = check_scores(methods, warm, paired_subset=True)
        self.assertEqual({(t["key"], t["policy"], t["warm"]) for t in checks}, expected_checks("width"))
        self.assertEqual(len(checks), 4)
        routes = []
        for n in (63, 2047):
            for w in (48, 64):
                view, _, _ = sample_paths(n, w, "cpu")
                routes.append(dict(prefix=n, width=w, identical_rows=w,
                                   committed=int(view[-1].sum()), identical_next=True))
        proof = dict(wide_attention=[[48, 20, 48], [64, 20, 64]], wide_routes=routes, wide_grids=grids)
        validate_checks(proof)
        for key, val in proof.items():
            with self.assertRaises(ValueError):
                validate_checks(proof | {key: val[:-1]})
        routes[1]["identical_next"] = False
        with self.assertRaises(ValueError):
            validate_checks(proof)
        drafts[ARMS[-1]].refiner.divisor = 2.
        with self.assertRaises(ValueError):
            check_grids(methods, warm)

    def test_distinct_verified_width_depth_and_final_partial_step(self):
        for name, setting in WIDE_SPINE.items():
            n, d = setting.nodes, setting.depth
            check_events(name, [], 1, 0)
            check_events(name, [[n, d, d+1, 0], [n, 2, 2, 0]], d+4, d+2)
            check_events(name, [[n, d, d+1, 0]], d+2, d)
            for invalid in ([[31, 0, 1, 0]], [[n, 0, 1, 1]], [[n, True, 1, 0]], [[n, d+1, d+2, 0]],
                            [[n, 1, 1, 0], [n, 0, 1, 0]], [[n, 2, 1, 0]], [[n, 1, 0, 0]]):
                with self.assertRaises(ValueError):
                    check_events(name, invalid, 1+sum(r[2] for r in invalid), sum(r[1] for r in invalid))
        with self.assertRaises(ValueError):
            check_events("graph-15", [[15, 1, 2, 0]], 2, 1)
        with self.assertRaises(ValueError):
            check_events("graph-15", [[15, 1, 2, 0]], 3, 0)

    def test_pair_all_widths_with_each_original_including_native(self):
        for profile in ("width", "dspine-width"):
            with TemporaryDirectory() as temp:
                path = Path(temp)
                data = fixture(path, profile)
                records, _ = collect(path, data)
                totals, metrics = summary(records, data, lambda i, ids: "correct" if i else "wrong")
                self.assertEqual(len(totals), 11 if profile == "width" else 13)
                comparisons = pairs(metrics, draws(4), True)
                for label, spec in WIDE_SPINE.items():
                    name = "dspine/"+label
                    refs = {r["reference"] for r in comparisons if r["method"] == name}
                    baseline = next(p for p, s in SETUPS.items() if s.depth == spec.depth and s.nodes == 31)
                    self.assertTrue({"target/serial", "transformers/generate", "dspine/graph-15",
                                     "dspine/"+baseline} <= refs)
                    if profile == "dspine-width":
                        self.assertTrue({"sglang/target", "sglang/dspine"} <= refs)
                row = records[name][1, 1]
                row["verification"][0][0] = 31
                row["trace"] = digest(row["verification"])
                with self.assertRaises(ValueError):
                    validate_records(records, 4)
