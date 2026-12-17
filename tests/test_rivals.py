import unittest

import torch

from training.reuse.rivals import _head_weights, block_visibility
from training.reuse.spine import select_reference, write_reference


class RivalTests(unittest.TestCase):
    def test_visibility_keeps_context_and_self(self):
        mask = block_visibility(torch.arange(29)[None], 7, 16)
        self.assertEqual(tuple(mask.shape), (1, 1, 16, 23))
        self.assertEqual(mask[0, 0].sum(1).tolist(), list(range(8, 24)))
        self.assertTrue(mask[0, 0, :, :8].all())
        with self.assertRaises(ValueError):
            block_visibility(torch.arange(15)[None], 1, 15)

    def test_reject_mixed_state(self):
        self.assertEqual(_head_weights({"bridge.foo": 1}, "bridge."), {"foo": 1})
        with self.assertRaises(ValueError):
            _head_weights({"bridge.foo": 1, "bar": 0}, "bridge.")

    def test_feature_write_cannot_read_future(self):
        torch.manual_seed(412)
        raw = torch.randn(16, 6)
        read = torch.randn(5, 6)
        book = torch.randn(20, 5)
        packed = torch.randn(9, 5)
        bias = torch.randn(3)
        write = torch.randn(6, 3)
        def run(h, anchor):
            return write_reference(h, torch.tensor([anchor]), read, book, packed, bias, write)
        out, (saved, rms, z) = run(raw, 4)
        self.assertTrue(torch.equal(raw, saved))
        torch.testing.assert_close(rms, raw.square().mean(-1).sqrt())
        self.assertTrue(torch.equal(raw[0], out[0]))
        new = raw.clone()
        new[10:] += 17
        self.assertTrue(torch.equal(out[:10], run(new, 4)[0][:10]))
        other = run(raw, 6)[0]
        self.assertFalse(torch.equal(out[1], other[1]))
        self.assertTrue(torch.equal(out[2:], other[2:]))
        self.assertTrue(torch.isfinite(run(torch.zeros_like(raw), 4)[0]).all())

    def test_selector_follows_predecessors(self):
        torch.manual_seed(17)
        raw, rms, z = torch.randn(16, 7), torch.rand(16), torch.randn(16, 9)
        head, norm = torch.randn(23, 7), torch.randn(7)
        tg, tsv, bias = torch.randn(23, 3), torch.randn(23, 6), torch.randn(3)
        cand = torch.stack([torch.randperm(23)[:16].sort().values for _ in range(15)])
        ids = torch.tensor([[6]+[1]*15])
        answer = select_reference((raw, rms, z), norm, cand, ids, head, tg, tsv, bias)
        path = [6]
        for i, choices in enumerate(cand, 1):
            gate, v = tsv[path[-1]].chunk(2)
            message = torch.sigmoid(z[i, :3]+gate+bias)*v
            score = head[choices] @ (norm*raw[i]) + rms[i]*(tg[choices] @ message)
            path.append(int(choices[score.argmax()]))
        self.assertEqual(answer.tolist(), [path[1:]])


if __name__ == "__main__":
    unittest.main()
