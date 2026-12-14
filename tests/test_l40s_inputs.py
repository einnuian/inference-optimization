"""Cover split protection, multi-turn truncation and signed token storage."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from training.reuse import l40s_inputs as select, l40s_tokens as tokens


class TrainingInputs(unittest.TestCase):
    def test_protect_groups_even_when_only_the_duplicate_is_in_the_public_split(self):
        def row(i, key, group, reason="included", split="train"):
            return dict(id=f"shard:{i}", input_sequence_sha256=key, reason=reason, split=split, group_id=group)
        dup = "duplicate-input-sequence"
        cases = [row(0, "a", "A"), row(1, "a", "A", dup), row(2, "b", "B", split="test"),
                 row(3, "b", "B", dup), row(4, "c", "C"), row(5, "d", "D")]
        result = select.approval(cases, {"shard": 0}, [True, True, False, True, True, False], [1]*6, {"C"})
        self.assertEqual(result, {0: "A", 1: "A"})
        cases[1]["group_id"] = "E"
        with self.assertRaises(ValueError):
            select.approval(cases, {"shard": 0}, [True]*6, [1]*6, {"C"})

    def test_zero_token_and_malformed_chats(self):
        def parser(*args):
            return {"input_ids": torch.tensor([0, 11, 0]), "loss_mask": torch.tensor([0, 0, 1])}

        row = {"conversations": [{"content": "one"}, {"content": "two"}]}
        self.assertEqual(tokens.encode(row, None, parser).tolist(), [0, 11, -1])
        row["conversations"][1]["content"] = "<|im_start|>"
        self.assertIsNone(tokens.encode(row, None, parser))
        self.assertEqual(tokens.eligible(np.array([-1, 1] * 14)), 0)

    def test_overlap_across_shards_and_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            dest = tmp / "out"
            dest.mkdir()
            a = np.array([11, 2] + [-4]*3070 + [9] + [-6]*1023 + [8] + [-2]*22, dtype="<i4")
            a.tofile(tmp / "0")
            a.tofile(tmp / "1")
            parts = [(0, [(3, 0, len(a))], Counter(replies=3), set()),
                     (1, [(7, 0, len(a))], Counter(replies=3), {"A"})]
            inv = tokens.assemble(tmp, parts, {3: "A", 7: "B"}, {7}, dest, 6)
            self.assertEqual(np.fromfile(dest / "tokens.bin", dtype="<i4").tolist(), a.tolist())
            self.assertEqual([inv["limits"][str(cap)]["replies"] for cap in tokens.LIMITS], [1, 2, 3])
            self.assertEqual(inv["limits"]["8192"]["fallback_replies"], 3)
            self.assertEqual(np.load(dest / "counts.npy")[3], 3070)
            self.assertEqual(np.load(dest / "index-3072.npy")[0].tolist(), [0, 3072, 7, 1, 1])
            json.dumps(inv)
