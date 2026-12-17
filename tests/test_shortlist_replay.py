"""Require the exact study before combining the fixed-update students."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact import TOY
from training.candidate_retention import sha_file, write_json
from training.reuse.compact import Compact
from training.reuse.diagnostic import compact_models, read_compact
from training.reuse.shortlist_replay import TRAIN_RELEASE, verify_spec
from training.reuse.shortlist_train import MILESTONES, RULES, publish, signature
from training.reuse.supervision import selection


class ReplayTests(TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            self.model = Compact(TOY)
        with patch.dict("os.environ", REUSE_COMMIT=TRAIN_RELEASE), \
                patch("torch.get_num_threads", return_value=16):
            self.spec = signature(selection(range(18618), 18432), self.model)
        v = {k: dict(windows=128, possible=887, matched=0) for k in RULES}
        self.p = dict(step=256, validated=256, curve={str(s): deepcopy(v) for s in MILESTONES},
                      sampling="e"*64, tokens=3235040, anchors=129260, rows=897637,
                      extra_teacher_positions=1200000, auxiliary_anchors=640000, auxiliary_rows=4480000,
                      with_extra=2000, primary_positions=626111, combined_positions=1500000,
                      candidate_total=100000, candidate_rows=300000000)

    def test_changed_spec_or_training_counts(self):
        verify_spec(self.spec, self.p)
        for k, value in (("seed", 43), ("maximum", 128), ("candidates", 3), ("order", "f"*64),
                         ("teacher", "a"*40), ("release", "x"*40), ("threads", 8)):
            with self.assertRaises(ValueError):
                verify_spec(dict(self.spec, **{k: value}), self.p)
        for k in ("sampling", "primary_positions", "extra_teacher_positions"):
            with self.assertRaises(ValueError):
                verify_spec(self.spec, dict(self.p, **{k: "x" if k == "sampling" else 0}))

    def test_replay_checks_member_and_source(self):
        with TemporaryDirectory() as tmp, patch("training.reuse.shortlist_replay.Compact",
                                                side_effect=lambda: Compact(TOY)):
            folder = Path(tmp)
            models = {k: self.model for k in RULES}
            publish(folder, models, self.spec, self.p)
            files = [folder/f"{k}-0256.pt" for k in RULES]
            students, hashes = compact_models(files)
            self.assertEqual(set(students), {f"prefix-shortlist-{k}-256" for k in RULES})
            self.assertEqual(hashes["prefix-shortlist-new-256"], sha_file(files[-1]))
            self.assertTrue(all(not m.training for m in students.values()))
            other = folder/"other"
            other.mkdir()
            publish(other, models, self.spec, dict(self.p, sampling="f"*64))
            with self.assertRaisesRegex(ValueError, "joint run"):
                compact_models([files[0], other/files[1].name])
            with self.assertRaisesRegex(ValueError, "receipt"):
                read_compact(files[0], receipt={})
            files[0].write_bytes(files[-1].read_bytes())
            with self.assertRaisesRegex(ValueError, "fixed checkpoint"):
                read_compact(files[0])
            write_json(folder/"trained.json", dict(signature=self.spec, progress=self.p, checkpoints={}))
            with self.assertRaisesRegex(ValueError, "fixed checkpoint"):
                read_compact(files[1])
