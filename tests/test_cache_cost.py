"""Test controlled and native task costs on the same answers and the same card."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.reuse.cache_cost import attach, validate_checks, validate_records
from training.reuse.artifacts import digest
from training.reuse.native_panel import controlled_methods
from training.reuse.native_score import collect, draws, pairs, summary, usage

try:
    from test_native_score import fixture
except ImportError:
    from .test_native_score import fixture


class TestCacheCost(unittest.TestCase):
    def test_controlled_and_sglang_records(self):
        for profile in ("cache", "dspine-cache"):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                data = fixture(folder, profile)
                rows, _ = collect(folder, data)
                self.assertEqual(len(rows), 8 if profile == "cache" else 10)
                def grade(i, ids):
                    return "wrong" if i == 1 else "correct"
                totals, metrics = summary(rows, data, grade)
                self.assertTrue(all(x["gpu_s_per_correct"] == 8/6 for x in totals))
                contrast = pairs(metrics, draws(4), True)
                refs = {x["reference"] for x in contrast if x["method"] == "dspine-cache/graph-15"}
                self.assertTrue({"target/serial", "target-cache/serial", "dspine/graph-15"} <= refs)
                self.assertEqual("sglang/dspine" in refs, profile == "dspine-cache")
                self.assertTrue(all(x["identical"] == 8 for x in contrast))
                row = rows["dspine-cache/graph-15"][1, 2]
                for bad in (dict(ids=[3,9]), dict(rounds=2), dict(accepted=1), dict(trace=""),
                            dict(trace="f"*64)):
                    with patch.dict(row, bad), self.assertRaises(ValueError):
                        validate_records(rows, 4)
                with self.assertRaises(ValueError):
                    usage(dict(method="target-cache/serial", ids=[3,9], rounds=1, accepted=1))

    def test_share_drafts_and_check_warmup(self):
        decoder, other = object(), object()
        keys = controlled_methods("cache")
        methods = {key: (decoder, None if key[0]=="target" else object()) for key in keys[:4]}
        warm = [(i, torch.ones(1, 10)) for i in range(2)]
        checks = dict(outputs={"/".join(m): [digest([1,2])]*2 for m in methods})
        with patch("training.reuse.cache_cost.create", return_value=other), \
                patch("training.reuse.cache_cost.prepare_prefix") as prefill, \
                patch("training.reuse.cache_cost.run_one", return_value={"ids":[1,2]}):
            attach(methods, checks, object(), warm, set())
        self.assertEqual(list(methods), keys)
        self.assertEqual([c.args[-1].size(1) for c in prefill.call_args_list], [63, 2047])
        for k, p in keys[:4]:
            self.assertEqual(methods[k+"-cache", p], (other, methods[k, p][1]))
        with self.assertRaises(ValueError):
            validate_checks(checks|dict(cache_prefixes=[63]))
        checks["outputs"]["target-cache/serial"][0] = "changed"
        with self.assertRaises(ValueError):
            validate_checks(checks)
