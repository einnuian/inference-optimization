import unittest

import torch

from training.reuse.alignment import result, sample, summarize


class TestAlignment(unittest.TestCase):
    def test_matching_sources_and_distinct_groups(self):
        local = [dict(group_id=i//2, turn_index=1+i%2*2, source=i//2%3) for i in range(60)]
        public = [dict(group_id=100+i, source=i%3) for i in range(24)]
        pairs = sample(local, public, 21)
        self.assertEqual(len({local[i]["group_id"] for i, _ in pairs}), 21)
        for i, j in pairs:
            self.assertEqual(local[i]["source"], public[j]["source"])
            self.assertEqual(local[i]["turn_index"], 1)
        with self.assertRaises(ValueError):
            sample(local[:1], public, 4)

    def test_first_error_and_short_windows(self):
        logits = torch.eye(4)
        a = result([0, 0, 2, 3], logits)
        self.assertEqual((a["first"], a["consecutive"], a["matches"]), (1, 1, 3))
        b = result([0], logits[:1])
        batch = [dict(public=dict(group=i, **r), local=dict(group=i+10, **r))
                 for i, r in enumerate([a, b])]
        s = summarize(batch)["local"]["prefix"]
        self.assertEqual((s["1"], s["2"], s["7"]), ([2, 2], [0, 1], [0, 0]))
        with self.assertRaises(ValueError):
            summarize(batch*2)
        with self.assertRaises(ValueError):
            result([0, 1], logits)
