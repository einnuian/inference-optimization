"""Exercise explicit labels, frozen storage and the full one-card optimizer path."""
from dataclasses import replace
import unittest

import torch

from test_l40s_spine import SMALL, Teacher
from training.reuse.l40s_spine import blocks, DSpine
from training.reuse.spine_pilot import Update, backward, example
from training.reuse.supervision import positions


class PilotTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.row = dict(prompt_ids=[7, 5], completion_ids=list(range(1, 12)),
                        assistant_loss_mask=[0, 0] + [1]*11, id="abc")
        self.cfg = replace(SMALL, slots=8, anchors=64)

    def test_labels_and_truncated_ends_match_compact(self):
        ids, mask, starts, receipt = example(self.row, 0, "cpu")
        pos, keep = blocks(mask[0], self.cfg, starts)
        self.assertEqual(sorted(starts.tolist()), list(range(2, 12)))
        _, pred, valid = positions(2, 11, (starts-1).tolist(), 7, "cpu")
        torch.testing.assert_close(keep[:, 1:], valid)
        torch.testing.assert_close(ids[0, pos[keep]], ids[0, pred[valid]+1])
        self.assertEqual(receipt["labels"], int(valid.sum()))
        for bad in [[1], [-1], [12], [2, 2], []]:
            with self.assertRaises(ValueError):
                blocks(mask[0], self.cfg, torch.tensor(bad, dtype=torch.long))

    def test_sharing_and_two_steps(self):
        teacher = Teacher().eval().requires_grad_(False)
        net = DSpine(teacher, "cpu", self.cfg, chunk=16, share_frozen=True)
        self.assertEqual(net.head.data_ptr(), teacher.head.weight.data_ptr())
        frozen = net.head.clone()
        old = net.fc.weight.detach().clone()
        runner = Update(net)
        for step in (1, 2):
            for cursor in range(2):
                loss, _ = backward(net, teacher, self.row, cursor, step, 2)
                self.assertTrue(torch.isfinite(loss))
                runner.collect()
                self.assertTrue(all(p.grad is None for p in net.parameters()))
            lr, norm = runner.step(step)
            self.assertAlmostEqual(lr, 4e-4 * step / 64)
            self.assertGreater(norm, 0.)
        self.assertFalse(torch.equal(old, net.fc.weight))
        torch.testing.assert_close(net.head, frozen)
        self.assertFalse(any(p.grad is not None for p in teacher.parameters()))

    def test_accumulation(self):
        net = torch.nn.Linear(4, 4, bias=False).bfloat16()
        runner = Update(net)
        for v in (1., .001, -1.):
            net.weight.grad = torch.full_like(net.weight, v)
            runner.collect()
        expected = torch.full_like(net.weight, .001).float()
        torch.testing.assert_close(runner.master["weight"].grad, expected)
