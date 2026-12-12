import copy
import hashlib
import unittest

from training.reuse.complete_math import GROUPS, SCRATCH, case_record
from training.reuse.graphdraft import pattern_for
from training.reuse.math_panel import CAP, Item
from training.reuse.math_summary import summarize, validate
from training.reuse.serving import plan


def rows(seconds, native, n=8):
    values = []
    for rep in (0, 1):
        for batch in ((1, 4) if native else (1,)):
            for group in plan(n, rep, batch):
                outcomes = ("correct", "wrong", "no_box", "capped", "invalid_box", "correct", "correct", "wrong")
                responses = [dict(index=i, output=hashlib.sha256(str(i).encode()).hexdigest(),
                                  outcome=outcomes[i], tokens=CAP if i == 3 else 8) for i in group]
                values.append(dict(batch=batch, repeat=rep, seconds=seconds, responses=responses))
    return values


class TestCompleteAnswers(unittest.TestCase):
    def setUp(self):
        self.identity = dict(n=8, slurm="job", gpu="A6000", cap=CAP)
        self.data = {"target/serial": rows(6, False), "vllm/target": rows(4, True),
                     "vllm/dspark": rows(2, True), "dspine/graph-15": rows(1, False)}

    def summary(self):
        return {(v["method"], v["batch"]): v for v in summarize(self.identity, self.data, trials=200)}

    def test_correct_cost_includes_all_attempts_and_charges_a_batch_once(self):
        result = self.summary()
        x = result["dspine/graph-15", 1]
        self.assertEqual((x["questions"], x["attempts"], x["correct"], x["capped"]), (8, 16, 6, 2))
        self.assertEqual(x["tokens"], (7*8+CAP)*2)
        self.assertAlmostEqual(x["gpu_seconds_per_correct"], 16/6)
        self.assertEqual(x["own_ratio"], 6)
        self.assertEqual(x["serving_dspark_ratio"], 2)
        y = result["vllm/dspark", 4]
        self.assertAlmostEqual(y["gpu_seconds_per_correct"], 8/6)
        self.assertEqual(y["own_ratio"], 2)
        self.assertEqual(y["dspine_ratio"], "")

    def test_parity_before_comparison(self):
        rec = self.data["dspine/graph-15"][0]["responses"][0]
        rec["output"] = "a"*64
        r = self.summary()["dspine/graph-15", 1]
        self.assertEqual(r["own_ratio"], "")
        self.assertEqual((r["repeated"], r["vllm_match"]), (7, 15))
        self.data["vllm/dspark"][0]["responses"][0]["output"] = "a"*64
        self.assertEqual(self.summary()["dspine/graph-15", 1]["serving_dspark_ratio"], "")

    def test_consistency_and_missing_responses(self):
        for field, value in (("seconds", 0), ("batch", 4), ("repeat", 1)):
            samples = copy.deepcopy(self.data["target/serial"])
            samples[0][field] = value
            with self.assertRaises(ValueError):
                validate(samples, 8, False)
        with self.assertRaises(ValueError):
            validate(self.data["vllm/target"][:-1], 8, True)
        self.data["vllm/dspark"][0]["responses"][0]["outcome"] = "wrong"
        with self.assertRaises(ValueError):
            self.summary()

    def test_methods_and_no_individual_token_exports(self):
        for key, choices in GROUPS:
            if key != "target":
                for policy in choices:
                    pattern_for(key, policy, "cpu")
        self.assertIn("graph-tree-recursive-7-segments", SCRATCH)
        record = case_record(Item(1, [54, 12], "123"), "correct",
                             dict(ids=[1, 2, 3], rounds=1, accepted=2))
        self.assertEqual(set(record), {"index", "tokens", "output", "rounds", "accepted", "outcome"})
