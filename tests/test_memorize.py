import contextlib
import io
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from training.reuse.compact import Compact, Config
from training.reuse.memorize import make_batches, mask_until_eos, run_arm, summarize, windows


class Memory:
    def __init__(self, sequence):
        self.x = sequence

    def crop(self, length):
        if length > self.x.size(1):
            raise ValueError("Tried to restore a discarded history")
        self.x = self.x[:, :length]


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(41, 16).requires_grad_(False)
        self.lm = nn.Linear(16, 41, bias=False).requires_grad_(False)

    def model(self, input_ids, past_key_values=None, **kw):
        prefix = past_key_values.x if past_key_values is not None else input_ids[:, :0]
        x = torch.cat([prefix, input_ids], 1)
        y = self.emb(x).cumsum(1)[:, -input_ids.size(1):]
        return SimpleNamespace(hidden_states=(None, y), last_hidden_state=y, past_key_values=Memory(x))

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.lm


class TestLearnability(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.net = Teacher()
        self.c = Config(target=16, vocab=41, taps=(0,), window=6, slots=7,
                        width=16, ffn=32, heads=2, layers=1, rank=8)
        self.rows = [{"prompt_ids": [7, 2, 1, 9, 4, 3, 5],
                      "completion_ids": torch.randint(0, 41, (200,)).tolist(),
                      "group_id": i//2} for i in range(8)]
        self.order = windows(self.rows, 2, 3, self.c)
        self.batches = make_batches(self.net, self.rows, self.order, set(), self.c)

    def test_group_and_window_separation(self):
        self.assertEqual(len({self.rows[i]["group_id"] for i, _ in self.order}), 4)
        for i, (_, cuts) in enumerate(self.order):
            self.assertEqual(len(cuts), 6 if i < 2 else 3)
            self.assertTrue(all(abs(j-k) >= 7 for j in cuts for k in cuts if j != k))
        with self.assertRaises(ValueError):
            windows(self.rows, 3, 3, self.c)

    def test_rebuilt_cache_matches_independent_prefix_calls(self):
        b, a = self.batches["fit"], self.batches["stored"]
        self.assertTrue(torch.equal(b.hidden[:, 0], a.hidden[:, 0]))
        self.assertTrue(torch.equal(b.previous[:, 0], a.previous[:, 0]))
        self.assertTrue(torch.equal(b.features[0], a.features[0]))
        self.assertTrue(torch.equal(b.actual[:, :-1], b.previous[:, 1:]))
        pos = 0
        for i, cuts in self.order[:2]:
            for cut in sorted(cuts[:3], reverse=True):
                row = self.rows[i]
                seq = row["prompt_ids"] + row["completion_ids"][:cut]
                self.assertEqual(a.actual[pos].tolist(), row["completion_ids"][cut:cut+7])
                for j in range(7):
                    expected = self.net.model(torch.tensor([seq])).last_hidden_state[0, -1]
                    torch.testing.assert_close(b.hidden[pos, j], expected)
                    seq.append(int(self.net.lm(expected).argmax()))
                pos += 1

    def test_loss_and_same_initialization(self):
        opts = dict(config=self.c, turns=2, steps=(0, 2))
        with contextlib.redirect_stdout(io.StringIO()):
            a = run_arm(self.net, self.batches, "prefix", "stored", **opts)
            b = run_arm(self.net, self.batches, "uniform", "fit", **opts)
            c = run_arm(self.net, self.batches, "overlap", "stored", **opts)
            d = run_arm(self.net.bfloat16(), self.batches, "overlap", "fit", **opts)
        self.assertLess(c[-1]["loss"], c[0]["loss"])
        self.assertLess(d[-1]["loss"], d[0]["loss"])
        self.net.float()
        for k in range(3):
            self.assertEqual(a[k]["consecutive"], b[k]["consecutive"])
            self.assertEqual(a[k]["consecutive"], c[k]["consecutive"])
        self.assertLess(a[-1]["loss"], a[0]["loss"])
        self.assertLess(b[-1]["loss"], b[0]["loss"])
        with self.assertRaises(ValueError):
            self.batches["fit"].loss(Compact(self.c), self.net, "uniform", 4)

    def test_stop_and_recovery(self):
        x = torch.tensor([[0, 1, 1, 2, 3, 4, 5], [7, 8, 9, 9, 0, 3, 1]])
        mask = mask_until_eos(x, {0, 9})
        y = x.clone()
        y[1, 1] = 2
        r = summarize(y, x, x, mask)
        self.assertEqual((r["consecutive"], r["forced"], r["n2"], r["n7"]), (2, 4, 1, 0))
        mask[0, 3] = True
        with self.assertRaises(ValueError):
            summarize(y, x, x, mask)
