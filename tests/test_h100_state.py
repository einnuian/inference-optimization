"""Exercise the same AdamW restart and durable checkpoint readers used in training."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.reuse import h100_state as st


def toy():
    net = torch.nn.Linear(4, 3).bfloat16()
    net.register_buffer("transfer_codes", torch.randn(4, 4))
    return net, st.Update(net)


def take(model, u, p):
    x = torch.arange(8).view(2, 4).bfloat16()
    for row in x:
        (model(row).float().square().mean() / st.BATCH).backward()
        u.collect()
    u.step(p["step"] + 1)
    st.advance(p, [dict(tokens=7, labels=5, anchors=2)] * st.BATCH, None, .5)


class StateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(64)
        self.model, self.u = toy()
        self.p = st.initial()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.spec = dict(release="v1", method="toy")
        for name, value in (("BATCH", 2), ("require_space", lambda *a: None)):
            m = patch.object(st, name, value)
            m.start()
            self.addCleanup(m.stop)

    def test_lr(self):
        self.assertEqual((st.PER_EPOCH, st.STEPS, st.WARMUP), (2338, 23380, 935))
        self.assertEqual(st.learning_rate(1), .0006 / 935)
        self.assertEqual(st.learning_rate(935), .0006)
        self.assertLess(st.learning_rate(936), .0006)
        self.assertAlmostEqual(st.learning_rate(23380), 0.)
        for step in (0, 23381, False):
            with self.assertRaises(ValueError):
                st.learning_rate(step)

    def test_exact_continuation(self):
        st.save(self.folder, self.spec, self.p, self.u)
        take(self.model, self.u, self.p)
        receipt = st.save(self.folder, self.spec, self.p, self.u)
        self.assertEqual(receipt["name"], "resume-b.pt")
        reference = self.p["batches"].copy()
        model, new = toy()
        p = st.resume(self.folder, self.spec, new, reference)
        self.assertEqual(p, self.p)
        torch.testing.assert_close(model.transfer_codes, self.model.transfer_codes, rtol=0, atol=0)
        take(model, new, p)
        take(self.model, self.u, self.p)
        self.assertEqual(p, self.p)
        torch.testing.assert_close(new.master, self.u.master, rtol=0, atol=0)
        torch.testing.assert_close(new.opt.state_dict(), self.u.opt.state_dict(), rtol=0, atol=0)
        st.save(self.folder, self.spec, p, new)
        self.assertEqual(len(list(self.folder.glob("*.pt"))), 2)

    def test_missing_resume_and_edited_signature(self):
        with self.assertRaises(FileNotFoundError):
            st.resume(self.folder, self.spec, self.u)
        take(self.model, self.u, self.p)
        r = st.save(self.folder, self.spec, self.p, self.u)
        with self.assertRaisesRegex(ValueError, "identity"):
            st.resume(self.folder, {}, self.u)
        with self.assertRaisesRegex(ValueError, "exposure"):
            st.resume(self.folder, self.spec, self.u, ["9" * 64])
        path = self.folder / r["name"]
        with path.open("r+b") as handle:
            handle.write(b"BAD!")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            st.resume(self.folder, self.spec, self.u)

    def test_invalid_moments_and_transfer_codes(self):
        take(self.model, self.u, self.p)
        saved = st.state(self.spec, self.p, self.u)
        for key, value in (("step", torch.tensor(88.)), ("exp_avg", torch.zeros(1))):
            cp = copy.deepcopy(saved)
            cp["optimizer"]["state"][0][key] = value
            with self.assertRaises(ValueError):
                st.restore(cp, self.spec, self.u)
        with self.assertRaises(ValueError):
            st.restore(dict(saved, codes=None), self.spec, self.u)
        saved["optimizer"]["state"].pop(0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            st.restore(saved, self.spec, self.u)

    def test_incomplete_progress(self):
        with self.assertRaises(RuntimeError):
            self.u.step(1)
        self.model(torch.ones(4).bfloat16()).sum().backward()
        self.u.collect()
        with self.assertRaises(RuntimeError):
            st.save(self.folder, self.spec, self.p, self.u)
        with self.assertRaisesRegex(ValueError, "Different training windows"):
            st.advance(self.p, [{}, {}], ["a" * 64], .3)

    def test_crash_before_publish(self):
        st.save(self.folder, self.spec, self.p, self.u)
        take(self.model, self.u, self.p)
        with patch.object(st, "write_json", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                st.save(self.folder, self.spec, self.p, self.u)
        self.assertEqual(st.resume(self.folder, self.spec, toy()[1])["step"], 0)
        st.save(self.folder, self.spec, self.p, self.u)
        self.assertEqual(st.resume(self.folder, self.spec, toy()[1])["step"], 1)

    def test_bad_first_readback_never_publishes(self):
        take(self.model, self.u, self.p)
        self.p["validations"]["1"] = dict(matched=4)
        save = torch.save
        for field in ("weight", "codes"):
            with self.subTest(field=field):
                def corrupt(payload, file):
                    copy_ = copy.deepcopy(payload)
                    tensor = copy_["codes"] if field == "codes" else copy_["model"]["weight"]
                    tensor[0, 0] += 1
                    save(copy_, file)

                with patch.object(torch, "save", side_effect=corrupt), self.assertRaises(ValueError):
                    st.freeze(self.folder, self.spec, self.p, self.u)
                self.assertEqual(list(self.folder.iterdir()), [])

    def test_small_candidate_with_no_optimizer(self):
        take(self.model, self.u, self.p)
        self.p["validations"]["1"] = dict(matched=4)
        r = st.freeze(self.folder, self.spec, self.p, self.u)
        self.assertEqual(r, st.freeze(self.folder, self.spec, self.p, self.u))
        with torch.no_grad():
            self.model.weight.add_(1)
        with self.assertRaisesRegex(ValueError, "Published weights differ"):
            st.freeze(self.folder, self.spec, self.p, self.u)
        loaded = st.load_verified(self.folder, r)
        self.assertEqual(set(loaded), {"model", "header", "codes"})
        self.assertEqual(loaded["model"]["weight"].dtype, torch.bfloat16)
        self.assertEqual(loaded["header"]["exposure"], st.digest(self.p["batches"]))
        self.assertEqual(json.loads((self.folder / "fixed-00001.json").read_text()), r)
