"""Pin supervision, initialization and the identity of every training arm."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact import TOY
from training.candidate_retention import write_json
from training.reuse.artifacts import read
from training.reuse.score_memory import ARMS, ScoreMemory
from training.reuse.score_replay import CONTEXT_RELEASE, TRAIN_RELEASE, restore, trace, verify
from training.reuse.score_train import publish, signature
from training.reuse.shortlist_train import MILESTONES
from training.reuse.supervision import selection


class ReplayTests(TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = root = Path(t.name)
        write_json(root/"contexts.json", dict(release=CONTEXT_RELEASE))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            m = ScoreMemory("original", TOY)
        models = {name: m for name in ARMS}
        with patch.dict("os.environ", REUSE_COMMIT=TRAIN_RELEASE), \
                patch("torch.get_num_threads", return_value=16):
            spec = signature(selection(range(18618), 18432), models, root)
        v = {k: dict(windows=128, possible=887, matched=0) for k in ARMS}
        p = dict(step=256, validated=256, curve={str(s): deepcopy(v) for s in MILESTONES},
                 sampling="d"*64, tokens=3235040, anchors=129260, rows=897637)
        publish(root, models, spec, p)
        self.data = read(root/"trained.json")

    def test_identity(self):
        verify(self.data, self.root)
        with patch("training.reuse.score_replay.ScoreMemory", side_effect=lambda a: ScoreMemory(a, TOY)):
            for k in ARMS:
                model, sha = restore(self.root/(k+".pt"), self.data, k)
                self.assertEqual(model.arm, k)
                self.assertEqual(sha, self.data["checkpoints"][k+".pt"])
                self.assertFalse(model.training)
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.data["progress"]["sampling"] = "e"*64
            with self.assertRaisesRegex(ValueError, "starting positions"):
                restore(self.root/"scores.pt", self.data, "scores")

    def test_signature_and_replaced_weights(self):
        for key, value in (("threads", 8), ("contexts", "e"*64), ("arms", list(reversed(ARMS))),
                           ("selection", ""), ("teacher", ""), ("release", ""), ("seed", 123)):
            modified = dict(self.data, signature=dict(self.data["signature"], **{key: value}))
            with self.assertRaises(ValueError):
                verify(modified, self.root)
        (self.root/"scores.pt").write_bytes((self.root/"original.pt").read_bytes())
        with self.assertRaisesRegex(ValueError, "recorded fixed"):
            restore(self.root/"scores.pt", self.data, "scores")
        write_json(self.root/"contexts.json", dict(release="changed"))
        with self.assertRaises(ValueError):
            verify(self.data, self.root)

    def test_trace_binds_reply_order_and_completion_lengths(self):
        rows = [dict(completion_ids=[0]*12)]*18618
        first = trace(rows)
        rows[selection(rows, 1)[0]] = dict(completion_ids=[0]*7)
        self.assertNotEqual(first, trace(rows))
        with self.assertRaisesRegex(ValueError, "order"):
            trace(rows[:-1])
