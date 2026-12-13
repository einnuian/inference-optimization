from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from test_temperature import Toy, Target, bridge
from test_native_score import fixture
from training.reuse.depth_benchmark import ARMS, grid_checks, validate_checks, validate_records
from training.reuse.graphdraft import prepare
from training.reuse.native_score import collect, draws, pairs, summary


class TestDepthBenchmark(unittest.TestCase):
    @torch.inference_mode()
    def test_real_search_and_equal_inputs_within_width(self):
        torch.manual_seed(8)
        model = Toy().eval()
        target = Target(model)
        drafts = prepare((model, bridge(model)), "dspine", ARMS, target, capture=False)
        methods = {("dspine", k): (target, v) for k, v in drafts.items()}
        warm = [(i, torch.randint(0, 41, (1, n))) for i, n in enumerate([15, 45])]
        rows = grid_checks(methods, warm)
        self.assertEqual(len(rows), 20)
        self.assertEqual({(r["computed"], r["depth"]) for r in rows},
                         {(15, 15), (23, 23), (31, 15), (31, 23), (31, 31)})
        checks = dict(depth_prefixes=[63, 2047], depth_grids=rows)
        validate_checks(checks)
        for bad in (rows[1:], rows+[rows[0]], [dict(rows[0], depth=99), *rows[1:]]):
            with self.assertRaises(ValueError):
                validate_checks(dict(checks, depth_grids=bad))
        drafts[ARMS[-1]].refiner.divisor = 1.
        with self.assertRaises(ValueError):
            grid_checks(methods, warm)

    def test_serial_chain_and_native_denominators(self):
        for profile in ("depth", "dspine-depth"):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                data = fixture(folder, profile)
                records, _ = collect(folder, data)
                totals, metrics = summary(records, data, lambda i, ids: "correct" if i else "wrong")
                self.assertEqual(len(totals), 12 if profile == "depth" else 14)
                contrasts = pairs(metrics, draws(4), True)
                name = "dspine/"+ARMS[-1]
                refs = {q["reference"] for q in contrasts if q["method"] == name}
                self.assertTrue({"target/serial", "dspine/graph-15", "dspine/"+ARMS[1]} <= refs)
                self.assertEqual("sglang/dspine" in refs, profile == "dspine-depth")
                self.assertTrue(all(v["correct"] == 6 for v in totals))
                row = records[name][0, 1]
                for bad in ({"trace": "f"*64}, {"rounds": 2}, {"accepted": 32}, {"ids": [0, 9]}):
                    with patch.dict(row, bad), self.assertRaises(ValueError):
                        validate_records(records, 4)
