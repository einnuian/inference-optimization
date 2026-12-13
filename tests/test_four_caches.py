"""Check four private Qwen caches through independent and mixed-width calls."""
from dataclasses import replace
from unittest import TestCase

import torch

from test_paired_qwen import TinyQwen, draft
from training.reuse.paired_qwen import PairedQwen
from training.reuse.tree import TreeQwen


class FourCaches(TestCase):
    @torch.inference_mode()
    def test_full_queue_and_drain(self):
        torch.manual_seed(123)
        target = TinyQwen().eval()
        group = PairedQwen(target, 192, fixed=False, owners=4)
        baselines = [TreeQwen(target, 192, fixed=False) for _ in range(4)]
        starts = [3, 45, 11, 118]
        for i, n in enumerate(starts):
            ids = torch.randint(40, (1, n))
            for m in (group.banks[i], baselines[i]):
                m.step(ids, torch.arange(n))
        for sizes in ((16, 16, 16, 16), (16, 0, 32, 16), (0, 32, 0, 32), (0, 0, 64, 0)):
            blocks, expected = [], {}
            for i, width in enumerate(sizes):
                if not width:
                    continue
                ids, tree = draft(width)
                pos = torch.arange(starts[i], starts[i]+width)
                expected[i] = baselines[i].tree_step(ids, pos, tree.depth, tree.visible)
                blocks.append(group.block(i, ids, starts[i], tree))
            for b, obs in zip(blocks, group.verify(blocks), strict=True):
                ref = expected[b.owner]
                for x, y in zip([ref.logits, *ref.hidden_states],
                                [obs.logits, *obs.hidden_states], strict=True):
                    torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-6)
            for i, m in enumerate(group.banks):
                torch.testing.assert_close(m.storage, baselines[i].storage, rtol=2e-5, atol=2e-6)

    @torch.inference_mode()
    def test_limits_and_bank_isolation(self):
        target = TinyQwen().eval()
        group = PairedQwen(target, 128, fixed=False, owners=4)
        b = [group.block(k, torch.zeros(1, 16, dtype=torch.long), k+1) for k in range(4)]
        first = group.verify(b)
        group.banks[3].storage.normal_(10, 3)
        b[3].tokens.add_(7)
        second = group.verify(b)
        for i in range(3):
            self.assertTrue(torch.equal(first[i].logits, second[i].logits))
        self.assertFalse(torch.equal(first[3].logits, second[3].logits))
        x, tree = draft(32)
        for invalid in (b[:3]+[b[0]], b[:3]+[group.block(3, x, 1, tree)],
                        [replace(b[0], owner=4)], [replace(b[0], owner=-1)]):
            with self.assertRaises(ValueError):
                group.verify(invalid)
        with self.assertRaises(ValueError):
            PairedQwen(target, 128, fixed=False, owners=3)
