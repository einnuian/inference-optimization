from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from test_compact import Frozen, TOY
from training.reuse.coverage import counts
from training.reuse.overlap import OverlapDraft
from training.reuse.selection import consecutive, selection_panel, selection_score, validate_rollout
from training.reuse.train import persist, restore_or_start


class SelectionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_count_stops_on_first_error_or_eos(self):
        ids = torch.tensor([1, 2, 5, 4, 5])
        self.assertEqual(consecutive(ids, torch.arange(1, 6)).tolist(), [2, 1, 1, 1, 5])
        self.assertEqual(consecutive(ids, ids[:1]).tolist(), [1, 1, 0, 0, 1])
        self.assertEqual(consecutive(ids, ids[1:]).tolist(), [0, 0, 0, 1, 4])
        with self.assertRaises(ValueError):
            consecutive(ids[:1], ids)

    def test_select_by_accepted_progress(self):
        a = dict(matched=148, first=[79,128], both=[40,128])
        b = dict(matched=161, first=[77,128], both=[45,128])
        self.assertGreater(selection_score(b), selection_score(a))
        old = dict(first=[79,128], second=[61,128], kl=3.55)
        self.assertEqual(selection_score(old), (79, 61, -3.55))

    def test_validation_leaves_master_weights_untouched(self):
        student = OverlapDraft(TOY)
        saved = {k:v.clone() for k,v in student.state_dict().items()}
        target = Frozen().bfloat16()
        cases = [([torch.randn(4,12).bfloat16() for _ in TOY.taps],
                  torch.tensor([4]), torch.arange(n)) for n in [1, 4, 7]]
        values = validate_rollout(student, target, cases, lambda: False)
        self.assertEqual((values["windows"], values["possible"], values["both"][1]), (3,12,2))
        self.assertTrue(student.training)
        for k, v in student.state_dict().items():
            torch.testing.assert_close(v, saved[k], atol=0, rtol=0)
        self.assertIsNone(validate_rollout(student, target, cases, lambda: True))

    def test_counts_overlaps_and_end_of_answer(self):
        self.assertEqual(counts(24, [2, 0, 11, 22]), (4, 23, 18))
        with self.assertRaises(ValueError):
            counts(40, [4, 4])

    def test_refuse_wrong_features(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/"complete.json").write_text("{}")
            with self.assertRaises(ValueError):
                selection_panel(p, [], "cpu")

    def test_continuation_preserves_confidence_parameters_and_rejects_sampler_change(self):
        student = OverlapDraft(TOY)
        opt = torch.optim.AdamW(student.parameters())
        student.confidence.weight.sum().backward()
        opt.step()
        with TemporaryDirectory() as d:
            folder = Path(d)
            sig = dict(mode="overlap", sampler="matched", anchors=512)
            progress = dict(step=1, best=None)
            persist(folder/"last.pt", sig, progress, student, opt)
            other = OverlapDraft(TOY)
            opt2 = torch.optim.AdamW(other.parameters())
            self.assertEqual(restore_or_start(folder, other, opt2, sig), progress)
            torch.testing.assert_close(other.confidence.weight, student.confidence.weight)
            self.assertEqual(int(opt2.state[other.confidence.weight]["step"]), 1)
            with self.assertRaises(RuntimeError):
                restore_or_start(folder, other, opt2, dict(sig, sampler="assistant"))
