"""Check four full proposals under independent cache positions and request exits."""
from itertools import combinations
import unittest

import torch

from test_paired_qwen import TinyQwen, draft
from training.reuse.paired_qwen import PairedQwen
from training.reuse.tree import TreeQwen


class Groups(unittest.TestCase):
    def test_every_deployed_shape_has_a_unique_key(self):
        from training.reuse.packet_layout import LAYOUTS, shapes
        engine = PairedQwen(TinyQwen().eval(), 192, fixed=False, owners=4, row_limit=128)
        keys = [engine.key(blocks, 4, 128) for args in LAYOUTS for blocks in shapes(engine, *args)]
        self.assertEqual(len(keys), 90)
        self.assertEqual(len(set(keys)), len(keys))
        for k in keys:
            self.assertLessEqual(sum(n for _, n, tree in k), 128)
            self.assertEqual(tuple(sorted(k)), k)
        with self.assertRaises(ValueError):
            list(shapes(engine, 64, True))

    @torch.inference_mode()
    def test_four_chains_and_trees_match_independent_banks(self):
        torch.manual_seed(241)
        target = TinyQwen().eval()
        group = PairedQwen(target, 192, fixed=False, owners=4, row_limit=128)
        refs = [TreeQwen(target, 192, fixed=False) for _ in range(4)]
        starts = (1, 9, 61, 127)
        for i, n in enumerate(starts):
            x = torch.randint(40, (1, n))
            for q in (group.banks[i], refs[i]):
                q.step(x, torch.arange(n))
        for n, tree in ((1, False), (8, False), (16, False), (24, False), (32, False), (32, True)):
            blocks, expected = [], []
            for j, start in enumerate(starts):
                x, paths = draft(n) if tree else (torch.randint(40, (1, n)), None)
                blocks.append(group.block(j, x, start, paths))
                index = torch.arange(start, start+n)
                expected.append(refs[j].tree_step(x, index, paths.depth, paths.visible)
                                if tree else refs[j].step(x, index))
            for count in (4, 3, 2, 1):
                for ids in combinations(range(4), count):
                    computed = group.verify([blocks[i] for i in ids])
                    for i, item in zip(ids, computed, strict=True):
                        ref = expected[i]
                        for a, b in zip((item.logits, *item.hidden_states),
                                        (ref.logits, *ref.hidden_states), strict=True):
                            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
            for i in range(4):
                torch.testing.assert_close(group.banks[i].storage, refs[i].storage, atol=2e-6, rtol=2e-5)

    @torch.inference_mode()
    def test_disjoint_rows_across_the_64_row_boundary(self):
        torch.manual_seed(7184)
        target = TinyQwen().eval()
        m = PairedQwen(target, 128, fixed=False, owners=4, row_limit=128)
        blocks = []
        for i in range(4):
            x, paths = draft(32)
            blocks.append(m.block(i, x, 20, paths))
        original = m.verify(blocks)
        blocks[2].tokens.fill_(1)
        m.banks[2].storage.normal_()
        again = m.verify(blocks)
        self.assertEqual([torch.equal(a.logits, b.logits) for a, b in zip(original, again, strict=True)],
                         [True, True, False, True])
        x, paths = draft(48)
        with self.assertRaises(ValueError):
            m.verify(blocks[:3]+[m.block(3, x, 1, paths)])
        with self.assertRaises(ValueError):
            PairedQwen(target, fixed=False, owners=2, row_limit=128)
