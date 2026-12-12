"""Check causal supervision, learning, checkpoint recovery and deferred feature updates."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.compact import Config, Compact, CompactDraft
from training.reuse.supervision import distill, positions, weights, validation_cut
from training.reuse.train import learning_rate, persist, restore_or_start


TOY = Config(target=12, vocab=17, taps=(0, 1), window=4, slots=7, width=16, ffn=24,
             heads=2, layers=2, rank=6)
ROW = dict(prompt_ids=[4, 3], completion_ids=[2, 5, 6, 9], id="tiny")


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(TOY.vocab, TOY.target)
        self.head = nn.Linear(TOY.target, TOY.vocab, bias=False)
        self.requires_grad_(False)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def model(self, input_ids, **_):
        h = self.emb(input_ids)
        v = h.cumsum(1)
        return NS(last_hidden_state=(v + h).tanh(), hidden_states=(h, v, v.sin()))


class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.model, self.target = Compact(TOY), Frozen()

    def test_positions(self):
        a, p, valid = positions(2, 4, [0, 2, 3], 7, "cpu")
        self.assertEqual(a.tolist(), [1, 3, 4])
        self.assertEqual(p[0].tolist(), [1, 2, 3, 4, 4, 4, 4])
        self.assertEqual(valid.sum(1).tolist(), [4, 2, 1])
        self.assertEqual(validation_cut(ROW, 1), validation_cut(ROW, 1))
        for bad in [[], [-1], [4]]:
            with self.assertRaises(ValueError):
                positions(2, 4, bad, 7, "cpu")

    def test_weights(self):
        ref = torch.tensor([[1, 2, 3, 4, 5]])
        mask = torch.tensor([[True]*4 + [False]])
        uniform = weights(ref, ref, mask, "uniform")
        good = weights(ref, ref, mask, "prefix")
        bad = weights(torch.tensor([[1, 0, 3, 4, 5]]), ref, mask, "prefix")
        torch.testing.assert_close(uniform, mask.float())
        torch.testing.assert_close(good[:, :2], bad[:, :2])
        torch.testing.assert_close(good[:, 2:], 4*bad[:, 2:])
        self.assertEqual(bad[0, -1], 0)

    def test_no_future_features(self):
        hidden = [torch.randn(8, 12, requires_grad=True) for _ in TOY.taps]
        anchor = torch.tensor([0, 1, 5])
        embed = torch.randn(3, 12)
        prev = self.model(self.model.memory(hidden), anchor, embed)
        prev.sum().backward()
        for h in hidden:
            self.assertTrue(h.grad[:5].abs().sum() > 0)
            self.assertEqual(h.grad[5:].abs().sum(), 0.)
            with torch.no_grad():
                h[5:].normal_(mean=13.)
        after = self.model(self.model.memory(hidden), anchor, embed)
        torch.testing.assert_close(prev, after, rtol=0., atol=0.)

    def test_online_alignment_after_deferral(self):
        all_ids = torch.tensor([[0, 4, 1, 2, 3, 5, 6, 4, 3]])
        y = self.target.model(all_ids)
        online = CompactDraft(self.model, self.target, "fresh")
        online.begin(all_ids, y, None, 2)
        for start, n in [(2, 2), (4, 3)]:
            sub = NS(hidden_states=tuple(t[:, start:start+n+2] for t in y.hidden_states))
            online.collect(sub, n)
        block, used = online.propose(all_ids, 7)
        feats = self.model.memory([h[0] for h in y.hidden_states[1:]])
        pred = self.model(feats, torch.tensor([7]), self.target.emb(all_ids[:, 7]))
        torch.testing.assert_close(block.base, self.target.head(pred))
        self.assertFalse(used)
        self.assertEqual(online.committed, 7)
        self.assertEqual(online.raw[0].shape[0], TOY.window)

    def test_learns_and_target_remains_frozen(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=.008)
        losses = []
        for _ in range(32):
            opt.zero_grad(set_to_none=True)
            loss, s = distill(self.model, self.target, ROW, [0, 1, 2, 3], "prefix")
            loss.backward()
            self.assertEqual(s[[3, 5, 6]].tolist(), [4., 3., 10.])
            self.assertTrue(all(p.grad is None for p in self.target.parameters()))
            for p in self.model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            opt.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], .50*losses[0])

    def test_bfloat16(self):
        self.target.bfloat16()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, stats = distill(self.model, self.target, ROW, [0, 2, 3], "uniform")
        loss.backward()
        self.assertTrue(torch.isfinite(stats).all())

    def test_resume(self):
        self.assertAlmostEqual(learning_rate(64), .0004)
        self.assertAlmostEqual(learning_rate(2304), .00004)
        def update(model, opt):
            opt.zero_grad(set_to_none=True)
            loss, _ = distill(model, self.target, ROW, [0, 2, 3], "prefix")
            loss.backward()
            opt.step()
        with TemporaryDirectory() as tmp:
            sig = {"config": asdict(TOY), "seed": 42}
            folder = Path(tmp)
            opt = torch.optim.AdamW(self.model.parameters())
            progress = restore_or_start(folder, self.model, opt, sig)
            update(self.model, opt)
            progress["step"] = 1
            persist(folder / "last.pt", sig, progress, self.model, opt)
            next_rng = torch.rand(3)
            update(self.model, opt)
            other = Compact(TOY)
            opt2 = torch.optim.AdamW(other.parameters())
            loaded = restore_or_start(folder, other, opt2, sig)
            self.assertEqual(loaded, progress)
            torch.testing.assert_close(next_rng, torch.rand(3))
            update(other, opt2)
            for a, b in zip(self.model.parameters(), other.parameters()):
                torch.testing.assert_close(a, b, rtol=0., atol=0.)
            with self.assertRaises(RuntimeError):
                restore_or_start(folder, other, opt2, dict(sig, seed=1))


if __name__ == "__main__":
    unittest.main()
