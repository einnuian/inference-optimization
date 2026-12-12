import unittest
from types import SimpleNamespace as NS

import torch

from training.reuse.offpath import candidates, chain, copy_prefix, walk


class Cache:
    def __init__(self):
        self.layers = []

    def update(self, keys, values, j):
        assert j == len(self.layers)
        self.layers.append(NS(keys=keys, values=values))

    def get_seq_length(self):
        return self.layers[0].keys.shape[2]


class OffPath(unittest.TestCase):
    def test_discarded_branch_has_only_committed_kv_before_the_mismatch(self):
        old = Cache()
        for j in range(2):
            old.update(torch.arange(7).reshape(1,1,7,1), torch.arange(7).reshape(1,1,7,1)+9, j)
        fork = copy_prefix(old, 4, Cache)
        self.assertEqual(fork.get_seq_length(), 4)
        self.assertEqual(fork.layers[1].keys.flatten().tolist(), [0,1,2,3])
        fork.layers[1].keys.fill_(8)
        self.assertEqual(old.layers[1].keys.flatten().tolist(), list(range(7)))
        with self.assertRaises(ValueError):
            copy_prefix(old, 8, Cache)

    def test_only_last_rejected_block_can_supply_an_absent_token(self):
        # Reference is anchor 42, then 55, 31, 56, 32, 2. At the first fork
        # 55 is absent. A discarded input suggests token 31 for the next call.
        seq = torch.tensor([23, 24, 42, 55, 31, 56, 32, 2])
        top = torch.zeros(5,16,dtype=torch.long)
        raw = torch.zeros(5,11,64)
        raw[:,:,1] = 1.
        raw[1,0,31] = raw[3,0,31] = raw[3,0,32] = 4.
        raw[4,0,2] = 5.
        h = NS(compute_step_bias=lambda x, _: torch.zeros(1,64))
        core = torch.tensor([0,1,2])
        seen = []
        def rejected(i, bad):
            seen.append((i, len(bad), int(bad[0])))
            return torch.full((len(bad),16), 31 if len(seen)==1 else 32)
        a = walk(seq,2,top,raw,h,core,"verified",rejected)
        self.assertEqual((a["rounds"], seen), (5,[]))
        b = walk(seq,2,top,raw,h,core,"rejected",rejected)
        self.assertEqual(seen, [(3,11,1), (5,10,1), (6,11,31)])
        self.assertEqual((b["rounds"], b["added_next"], b["gain"]), (4,2,1))
        self.assertEqual(int(chain(h,raw[0],seq[2],core)[0]),1)

    def test_last_block_is_cleared_after_a_full_match(self):
        raw = torch.zeros(14, 11, 64)
        raw[:,:,1] = 1.
        raw[-1,0,33] = 5.
        seq = torch.tensor([23, 42, 55]+[1]*11+[41,33])
        known = torch.zeros(14,16,dtype=torch.long)
        h = NS(compute_step_bias=lambda x, _: torch.zeros(1,64))
        called = []
        def replay(start, bad):
            called.append(start)
            return torch.full((len(bad),16), 33)
        out = walk(seq, 1, known, raw, h, torch.arange(3), "rejected", replay)
        self.assertEqual(called,[2])
        self.assertEqual((out["rounds"],out["added_next"],out["changed"]),(3,0,0))

    def test_previous_known_and_rejected_sets_have_explicit_limits(self):
        known = torch.arange(50*16).reshape(50,16)
        old = torch.full((11,16),900)
        def part(rule):
            return candidates(torch.arange(10), torch.arange(13), known, old, rule)
        self.assertNotIn(45,part("verified").tolist())
        self.assertIn(45,part("longer").tolist())
        self.assertNotIn(900,part("longer").tolist())
        self.assertIn(900,part("rejected").tolist())
        self.assertEqual(len(part("fixed")),10)
        with self.assertRaises(ValueError):
            candidates(torch.arange(10), torch.arange(13), known, old.repeat(2,1),"rejected")
