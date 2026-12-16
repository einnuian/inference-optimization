"""Test the protected prefix using complete, truncated and very short windows."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_compact import TOY, Frozen
from training.reuse.compact import Compact
from training.reuse.horizon_probe import compare, original, summarize


class Probe(unittest.TestCase):
    def test_signed_training_weights_and_copy_identity(self):
        m = Compact(TOY)
        state = m.state_dict()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"model.pt"
            torch.save(dict(model=state), p)
            module = "training.reuse.horizon_probe."
            with patch(module+"location", return_value=(p, "plain", "check")), \
                    patch(module+"read_compact", return_value=("plain", Compact(TOY).bfloat16(), "check")) as read:
                with self.assertRaises(ValueError):
                    original(None, "matched-4608")
                read.return_value = ("plain", m.bfloat16(), "check")
                copy, digest = original(None, "matched-4608")
                self.assertEqual(digest, "check")
                for k, v in copy.state_dict().items():
                    self.assertTrue(torch.equal(v, state[k]))
                self.assertTrue(all(t.requires_grad for t in copy.parameters()))

    def test_control_and_perturbation(self):
        torch.manual_seed(7)
        target = Frozen()
        m = Compact(TOY).eval()
        panel = [([torch.randn(k+1, TOY.target) for _ in TOY.taps], torch.tensor([k]), torch.arange(k+1))
                 for k in range(7)]
        rows = list(compare(m, target, panel))
        result = summarize(rows, 7)
        self.assertEqual(result["nested"], result["perturbed"])
        self.assertGreater(result["open"]["max_change"], result["nested"]["max_change"])
        self.assertEqual(result["original"]["possible"], 28)
        with self.assertRaises(ValueError):
            summarize(rows[1:], 7)
        with self.assertRaises(ValueError):
            summarize(rows+rows[:1], 7)
