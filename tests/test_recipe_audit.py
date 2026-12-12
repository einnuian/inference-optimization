from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from training.candidate_retention import sha_file
from training.reuse import recipe_audit as audit


class TestRecipeAudit(unittest.TestCase):
    def test_last_visible_prediction_is_index_4095(self):
        self.assertEqual(audit.bucket(4088, 7), "within")
        self.assertEqual(audit.bucket(4089, 7), "across")
        self.assertEqual(audit.bucket(4094, 1), "within")
        self.assertEqual(audit.bucket(4095, 1), "beyond")
        for start, length in [(-1, 1), (1, 0), (1, 8)]:
            with self.assertRaises(ValueError):
                audit.bucket(start, length)

    def test_include_crossing_and_short_windows_in_exactly_one_panel(self):
        rows = [
            dict(
                start=[10, 4090, 5001][i % 3],
                recorded=7,
                panel="selection" if i < 128 else "additional",
                length=5,
                models={"test": dict(hits=4)},
            )
            for i in range(384)
        ]
        with tempfile.TemporaryDirectory() as folder:
            panel = Path(folder)
            receipt = panel / "complete.json"
            receipt.write_text("test")
            with (
                patch.object(audit, "FEATURES", sha_file(receipt)),
                patch.object(audit, "load", return_value=rows),
            ):
                measurements = list(audit.windows(panel))
                self.assertEqual(len(measurements), 6)
                self.assertEqual(
                    [sum(r[k] for r in measurements) for k in ["windows", "slots", "matches"]],
                    [384, 1920, 1536],
                )
                for k, n in [("selection", 128), ("additional", 256)]:
                    self.assertEqual(sum(r["windows"] for r in measurements if r["panel"] == k), n)
                rows.pop()
                with self.assertRaises(ValueError):
                    list(audit.windows(panel))
                receipt.write_text("other")
                with self.assertRaises(ValueError):
                    list(audit.windows(panel))

    def test_pinned_source_required_and_replay_checks_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "deepspec" / "utils"
            path.mkdir(parents=True)
            (path / "optim.py").write_text('raise AssertionError("unapproved file")')
            with self.assertRaises(ValueError):
                list(audit.reference(Path(folder)))
        with self.assertRaises(ValueError):
            audit.trace(None, 12)

        class Dummy:
            def __init__(self, model, **kwargs):
                self.model = model
                self.fp32_params = [model.weight.detach().float().clone()]
                self.i = 0

            def step(self):
                self.i += 1
                self.fp32_params[0].add_(self.model.weight.grad.float())
                self.model.weight.data.copy_(self.fp32_params[0])

            def get_learning_rate(self):
                return self.i

            def state_dict(self):
                return self.i, self.fp32_params

            def load_state_dict(self, state):
                self.i, self.fp32_params = state

        class Wrong(Dummy):
            def load_state_dict(self, state):
                super().load_state_dict(state)
                self.i += 1

        with torch.random.fork_rng(devices=[]):
            self.assertEqual(audit.trace(Dummy, 35), list(range(35)))
            with self.assertRaises(ValueError):
                audit.trace(Wrong, 35)
