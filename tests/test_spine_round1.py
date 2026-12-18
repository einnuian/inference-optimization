"""Exercise the H100 data and restart contract with a small frozen CPU teacher."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_l40s_spine import SMALL, Teacher
from training.reuse import spine_round1 as run
from training.reuse.l40s_spine import blocks, DSpine
from training.reuse.spine_pilot import example, backward, Update
from training.reuse.supervision import positions
from training.reuse.update_inputs import supported


def row(length):
    return dict(prompt_ids=[11, 12], id="a", completion_ids=[j % 20 for j in range(length)],
                assistant_loss_mask=[0, 0] + [1]*length)


class LocalSpineTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(173)
        self.teacher = Teacher().eval().requires_grad_(False)
        self.cfg = replace(SMALL, anchors=64, slots=8)
        self.net = DSpine(self.teacher, "cpu", self.cfg, chunk=16, share_frozen=True)

    def test_boundaries_match_compact(self):
        for n in (1, 2, 7, 64, 77):
            ids, mask, anchors, record = example(row(n), 0, "cpu", self.cfg, rule="matched")
            pos, keep = blocks(mask[0], self.cfg, anchors, allow_boundary=True)
            cuts = (anchors-1).tolist()
            if n <= 64:
                self.assertIn(0, cuts)
            _, pred, valid = positions(2, n, cuts, 7, "cpu")
            torch.testing.assert_close(valid, keep[:, 1:])
            torch.testing.assert_close(ids[0, pos[keep]], ids[0, pred[valid]+1])
            self.assertEqual(int(keep.sum()), record["labels"])
            self.assertEqual(tuple(record[k] for k in run.COLUMNS[1:]), supported(n, cuts))
        with self.assertRaises(ValueError):
            blocks(mask[0], self.cfg, torch.tensor([0]), allow_boundary=True)

    def test_exposure_guard(self):
        record = example(row(2), 0, "cpu", self.cfg, rule="matched")[-1]
        self.assertEqual(run.measure([record]*8, (32, 16, 8, 24)), [32, 16, 8, 24])
        with self.assertRaises(ValueError):
            run.measure([record]*8, (32, 16, 8, 23))

    def test_restoring_reproduces_the_next_update(self):
        def advance(model, update, step):
            torch.manual_seed(42+step)
            for i in range(2):
                backward(model, self.teacher, row(4), i, step, 2, rule="matched")
                update.collect()
            update.step(step)
        original = Update(self.net)
        advance(self.net, original, 1)
        signature = {"sampler": "matched", "model": run.asdict(self.cfg)}
        progress = dict(run.fresh(), step=1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"resume.pt"
            with patch.object(run.shutil, "disk_usage") as usage:
                usage.return_value.free = 20 * 1024**3
                run.checkpoint(path, self.net, original, signature, progress)
            copy = DSpine(self.teacher, "cpu", self.cfg, chunk=16, share_frozen=True)
            copy.transfer_codes.zero_()
            other = Update(copy)
            with self.assertRaises(ValueError):
                run.restore(path, copy, other, {"different": True})
            self.assertEqual(run.restore(path, copy, other, signature), progress)
            advance(self.net, original, 2)
            advance(copy, other, 2)
            for k, v in self.net.state_dict().items():
                torch.testing.assert_close(v, copy.state_dict()[k], rtol=0., atol=0.)

    def test_short_end_to_end_run(self):
        expected = [(32, 16, 8, 24)]*2
        log = []
        with (tempfile.TemporaryDirectory() as d, patch.object(run, "STEPS", 2),
              patch.object(run, "SAVE", (1, 2)), patch.object(run, "COUNTS", (64, 48)),
              patch.object(run.shutil, "disk_usage") as usage,
              patch.object(run, "evaluate", return_value={"matched": 1}),
              patch.object(run.torch.cuda, "synchronize")):
            usage.return_value.free = 20 * 1024**3
            run.run([row(2)], [], [0]*16, expected, self.teacher, self.net, {}, Path(d),
                    lambda **event: log.append(event))
            self.assertEqual(log[-1]["event"], "complete")
            self.assertTrue((Path(d)/"fixed-0002.pt").is_file())
            self.assertEqual(run.read(Path(d)/"trained.json")["progress"]["counts"], [64,32,16,48])
