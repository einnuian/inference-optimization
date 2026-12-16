"""Check alignment, first differences and counterbalanced repeats on a short trace."""
from itertools import product
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.reuse.fork_gpu import PAIRS, PRECISIONS, SCHEDULES, analyze, cases, contrast, generate


def synthetic():
    rows = []
    for p, ts in PAIRS:
        for t, d, s, r in product(ts, PRECISIONS, SCHEDULES, range(2)):
            bad = s == "incremental" and d == "bf16"
            tail = [7, 2 if bad else 3, 1]
            rows.append(dict(prefix=p, forced=t, precision=d, schedule=s, repeat=r, start=p+1,
                             completion=[5]*p+[t]+tail, status="wrong" if bad else "correct",
                             scores=[dict(chosen=x, gap=0.) for x in tail]))
    return rows


class GpuFork(unittest.TestCase):
    def test_generation_alignment(self):
        class Model:
            device = "cpu"

            def __call__(self, input_ids, past_key_values, **kwargs):
                past_key_values.tokens += input_ids[0].tolist()
                logits = torch.zeros(1, 1, 12)
                logits[0, 0, past_key_values.tokens[-1]+1] = 2.
                return SimpleNamespace(logits=logits)

        def new_cache():
            tokens = []
            return SimpleNamespace(tokens=tokens, get_seq_length=lambda: len(tokens))

        with patch.dict(sys.modules, transformers=SimpleNamespace(DynamicCache=new_cache)):
            for schedule in SCHEDULES:
                out, scores = generate(Model(), [1, 2], [3, 7], {"eos": [10], "cap": 6}, schedule)
                self.assertEqual(out, [3, 7, 8, 9, 10])
                self.assertEqual([s["chosen"] for s in scores], out[2:])

    def test_only_the_disputed_tokens(self):
        rows = [dict(question=4187, kind="fork", history=[0]*p, reached=dict(a=t, b=u))
                for p, (t, u) in PAIRS]
        rows.append(dict(question=9))
        self.assertEqual([i for i, _, _ in cases(rows)], [0, 1])
        with self.assertRaises(ValueError):
            cases(rows[1:])

    def test_first_difference_after_a_shared_decision(self):
        rows = synthetic()
        data = analyze(rows)
        self.assertEqual(len(data), 4)
        a = data["13/369"]
        self.assertEqual(a["schedule"]["bf16"]["incremental/together"]["position"], 16)
        self.assertTrue(a["schedule"]["bf16"]["incremental/split"]["changed_grade"])
        self.assertTrue(a["schedule"]["upcast"]["incremental/split"]["equal"])
        self.assertTrue(a["precision"]["together"]["equal"])
        self.assertEqual(a["precision"]["incremental"]["right"]["chosen"], 3)
        self.assertEqual(data["70/702"]["schedule"]["bf16"]["incremental/together"]["position"], 73)
        cpu = analyze([x for x in rows if x["precision"] == "bf16" and not x["repeat"]], cpu=True)
        self.assertEqual(cpu["13/369"]["schedule"]["bf16"], a["schedule"]["bf16"])
        self.assertFalse(cpu["13/369"]["precision"])

    def test_integrity_checks(self):
        rows = synthetic()
        for incomplete in (rows[1:], rows+rows[:1]):
            with self.assertRaises(ValueError):
                analyze(incomplete)
        for field, value in (("status", "correct"), ("start", 3), ("scores", [])):
            with self.assertRaises(ValueError):
                analyze([dict(rows[0], **{field: value})]+rows[1:])
        rows[0]["scores"][0]["gap"] = 1.
        with self.assertRaisesRegex(ValueError, "Repeat changed"):
            analyze(rows)

    def test_different_histories_and_unaligned_scores(self):
        a, _, b = synthetic()[:3]
        a["scores"][1]["chosen"] = 3
        with self.assertRaises(ValueError):
            contrast(a, b)
        a["completion"][0] = 1
        with self.assertRaises(ValueError):
            contrast(a, b)
