"""Check content interventions and final head precision independently of Qwen weights."""
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest
import torch

from training.reuse.prompt_width import common, equal, projection, replay, setup


class Cache:
    def __init__(self):
        self.rows = []
        self.layers = [SimpleNamespace()]

    def get_seq_length(self):
        return len(self.rows)

    def crop(self, n):
        self.rows = self.rows[:n]


class Net:
    def __init__(self):
        self.head = torch.nn.Linear(4, 25, bias=False).bfloat16()

    def get_output_embeddings(self):
        return self.head

    def __call__(self, input_ids, past_key_values, **kwargs):
        c = past_key_values
        c.rows.extend(input_ids[0].tolist())
        v = torch.tensor(c.rows, dtype=torch.bfloat16)[None, None, :, None]
        c.layers[0].keys = v
        c.layers[0].values = v.clone()
        h = torch.full((1, 1, 4), c.rows[-1], dtype=torch.bfloat16)
        return SimpleNamespace(logits=self.head(h))


class Width(unittest.TestCase):
    def test_identical_tokens_and_registered_widths(self):
        a, b = [1]*76, list(range(46))
        for kind in ("plain", "real", "other", "zero"):
            for mode in ("one", "block", "joint"):
                widths = []
                c = Cache()
                def step(tokens):
                    c.rows.extend(tokens)
                    widths.append(len(tokens))
                if mode == "joint" and kind != "real":
                    with self.assertRaises(ValueError):
                        setup(step, c, a, b, kind, mode)
                    continue
                setup(step, c, a, b, kind, mode)
                self.assertEqual(c.rows, a+b)
                self.assertEqual(widths[0], 76 if kind == "plain" else 89)
                self.assertEqual(widths[-33:], [1]*33)
                self.assertEqual(widths.count(13), int(mode == "block"))

    @torch.inference_mode()
    def test_discarded_marker_and_projection(self):
        m = Net()
        w = m.head.weight.float()
        with patch.dict(sys.modules, transformers=SimpleNamespace(DynamicCache=Cache)):
            a = replay(m, w, [1]*76, list(range(46)), "real", "joint")
            b = replay(m, w, [1]*76, list(range(46)), "other", "one")
        self.assertEqual(a[0], b[0])
        self.assertTrue(equal(a[1], b[1]) and equal(a[2], b[2]))
        self.assertEqual(a[1].keys.shape[2], 76)
        self.assertEqual(a[2].keys.shape[2], 122)
        self.assertFalse(m.head._forward_pre_hooks)
        with self.assertRaises(ValueError):
            projection(m.head, torch.ones(1, 1, 4).bfloat16(), torch.full((25,), 1e4), w)

    def test_first_divergence_index(self):
        rows = [dict(prefix=13, forced=369, schedule=s, completion=[1]*46+[2 if i else 3],
                     status="wrong" if i else "correct", scores=list(range(33)))
                for i, s in enumerate(("incremental", "split", "together"))]
        seq, scores = common(rows)
        self.assertEqual((len(seq), scores["split"]), (46, 32))
        rows[0]["completion"][0] = 7
        with self.assertRaises(ValueError):
            common(rows)
