"""Check separate groups and the exact row each anchor may read."""
import unittest

import torch

from training.reuse.artifacts import digest
from training.reuse.greedy_states import (CAP, DATA_SHA, SHARDS, TAPS, TARGET, TRAIN,
                                           VALID, VERSION, offsets, pack, select, validate)


def row(i):
    return dict(id=str(i), conversation_id=f"c{i}", group_id=f"g{i}",
                prompt_ids=[i+1], source="test")


class GreedyStates(unittest.TestCase):
    def test_groups_and_prompt_exclusions(self):
        rows = [row(i) for i in range(10)]
        rows[1]["conversation_id"] = rows[0]["conversation_id"]
        rows[2]["group_id"] = rows[0]["group_id"]
        blocked = {digest(rows[3]["prompt_ids"])}
        selection = select(rows, [0], blocked, 6, "train")
        self.assertEqual({x["index"] for x in selection}, set(range(4, 10)))
        self.assertEqual(selection, select(rows, [0], blocked, 6, "train"))
        with self.assertRaises(ValueError):
            select(rows, [0], blocked, 7, "train")

    def test_prompt_and_answer_alignment(self):
        for n in (1, 31, 32, 33, 1024):
            for length in (1, 3, 128):
                end = n+length-1
                z = torch.arange(end, dtype=torch.bfloat16)[None, :, None]
                hidden = {i+1: z for i in TAPS}
                data = pack(hidden, list(range(n)), list(range(length)))
                base = data["base"]
                self.assertEqual(base, min(n, 32))
                self.assertEqual(data["features"].shape, (len(TAPS), base+length-1, 1))
                for j in range(length):
                    self.assertEqual(data["features"][0, base+j-1], z[0, n+j-1])
                with self.assertRaises(ValueError):
                    pack(hidden, [0]*(n+1), [0]*length)

    def test_frozen_manifest_and_independent_shards(self):
        data = [row(i) for i in range(TRAIN+VALID)]
        choices = select(data[:TRAIN], [], set(), TRAIN, "train")
        choices += select(data[TRAIN:], [], set(), VALID, "validation")
        inputs = dict(protocol=VERSION, target=TARGET, data=DATA_SHA, rows=choices,
                      cap=CAP, shards=SHARDS, identity=digest(choices))
        validate(inputs)
        self.assertEqual(sorted(j for s in range(SHARDS) for j in offsets(s)), list(range(TRAIN+VALID)))
        for s in range(SHARDS):
            self.assertEqual(sum(i < TRAIN for i in offsets(s)), 64)
            self.assertEqual(sum(i >= TRAIN for i in offsets(s)), 16)
        choices[-1]["conversation"] = choices[0]["conversation"]
        inputs["identity"] = digest(choices)
        with self.assertRaises(ValueError):
            validate(inputs)
        with self.assertRaises(ValueError):
            offsets(SHARDS)
