"""Check reproducible multi-turn supervision without a GPU or external data."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.reuse import h100_corpus as corpus
from training.reuse.l40s_spine import Preset, blocks


class CorpusTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        signed = [0, 2, -1, -2, -3, 7, 8] + [-4] * 11
        np.asarray(signed, dtype="<i4").tofile(self.folder / "tokens.bin")
        np.save(self.folder / "index-4096.npy", np.array([[0, 18, 77, 2, 1]], dtype=np.int64))
        np.save(self.folder / "counts.npy", np.array([1, 1, 1, 11], dtype=np.int64))
        self.inv = dict(target=corpus.TARGET, parser=corpus.PARSER,
                        source=dict(reference=corpus.LEDGER),
                        limits={"4096": dict(conversations=1, replies=2, fallback_replies=2, tokens=18)},
                        files={p.name: corpus.sha_file(p) for p in self.folder.iterdir()})
        self.manifest = self.folder / "manifest.json"
        self.manifest.write_text(json.dumps(self.inv))
        self.sha = hashlib.sha256(self.manifest.read_bytes()).hexdigest()

    def open_fixture(self):
        with patch.multiple(corpus, ROWS=1, MANIFEST_SHA256=self.sha):
            return corpus.Corpus(self.folder)

    def test_read_only_signed_ids(self):
        data = self.open_fixture()
        self.assertEqual(data.identity, corpus.digest(self.inv))
        self.assertEqual(len(data), 1)
        ids, mask = data.row(np.int64(0), "cpu")
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(mask.dtype, torch.long)
        self.assertEqual(ids.tolist(), [[0, 2, 0, 1, 2, 7, 8] + [3] * 11])
        self.assertEqual(mask.tolist(), [[0, 0, 1, 1, 1, 0, 0] + [1] * 11])
        ids.zero_()
        self.assertEqual(data.row(0, "cpu")[0][0, -1], 3)
        for bad in (-1, 1, True, 0.5):
            with self.assertRaises(IndexError):
                data.row(bad, "cpu")

    def test_pinned_manifest_checks_raw_bytes(self):
        with self.assertRaisesRegex(ValueError, "manifest.json"):
            corpus.Corpus(self.folder)
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "manifest.json"):
            self.open_fixture()

    def test_tampered_inputs(self):
        for name in self.inv["files"]:
            path = self.folder / name
            raw = path.read_bytes()
            path.write_bytes(raw + b"!")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.open_fixture()
            path.write_bytes(raw)

    def test_reject_bad_inventory(self):
        self.inv["limits"]["4096"]["replies"] = 3
        self.manifest.write_text(json.dumps(self.inv))
        self.sha = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.open_fixture()


class ExposureTest(unittest.TestCase):
    def test_full_epoch_order_and_resume(self):
        self.assertEqual(divmod(corpus.ROWS, 512), (2338, 180))
        expected = torch.randperm(1027, generator=torch.Generator().manual_seed(45))
        actual = corpus.order(1027, 3)
        np.testing.assert_array_equal(actual, expected.numpy())
        np.testing.assert_array_equal(corpus.order(1027, 0, 45), actual)
        self.assertEqual(corpus.row_seed(1027, 3, 512), 42 + 3 * 1027 + 512)
        with self.assertRaises(ValueError):
            corpus.row_seed(1027, 3, 1027)

    def test_multi_turn_and_truncated_tail(self):
        mask = torch.tensor([[0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1]])
        starts = corpus.sample(mask, 42)
        self.assertEqual(starts.tolist(), [1, 2, 5, 6, 7, 10])
        pos, valid = corpus.windows(mask, starts)
        self.assertEqual(pos.shape, (6, 7))
        self.assertEqual(pos[-1].tolist(), [11] * 7)
        self.assertEqual(valid.dtype, torch.bool)
        self.assertEqual(valid.sum(1).tolist(), [2, 1, 3, 2, 1, 1])
        self.assertEqual(pos[valid].tolist(), [2, 3, 3, 6, 7, 8, 7, 8, 8, 11])
        # DSpine includes a leading unscored anchor column.
        raw, keep = blocks(mask[0], Preset(slots=8), starts)
        self.assertTrue(torch.equal(keep[:, 1:], valid))
        self.assertTrue(torch.equal(raw[keep], pos[valid]))

    def test_cap_replay_and_global_rng(self):
        mask = torch.ones((1, 4096), dtype=torch.long)
        mask[:, ::5] = 0
        before = torch.get_rng_state()
        starts = corpus.sample(mask, 42)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertEqual(starts.unique().numel(), 512)
        self.assertEqual(starts.dtype, torch.long)
        self.assertTrue(torch.all(starts.diff() > 0))
        self.assertTrue(torch.all(mask[0, starts] & mask[0, starts + 1]))
        self.assertTrue(torch.equal(starts, corpus.sample(mask, 42)))
        self.assertFalse(torch.equal(starts, corpus.sample(mask, 43)))

    def test_deepspec_random_score_parity(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for stride in (0, 3, 17):
                mask = torch.ones((1, 4096), dtype=torch.long, device=device)
                if stride:
                    mask[:, ::stride] = 0
                valid = (mask[:, :-1] > .5) & (mask[:, 1:] > .5)
                self.assertGreater(int(valid.sum()), 512)
                rng = torch.Generator(device=device).manual_seed(1581)
                scores = torch.rand(1, 4095, device=device, generator=rng)
                scores[~valid] = 2.0
                expected = torch.sort(scores, dim=1)[1][:, :512].sort(dim=1)[0][0]
                state = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
                before = state()
                actual = corpus.sample(mask, 1581)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(before, state()))

    def test_receipt_binds_order_context_and_labels(self):
        ids = torch.arange(8)[None]
        mask = torch.tensor([[0, 1, 1, 1, 0, 1, 1, 1]])
        starts = corpus.sample(mask, 5)
        result = corpus.receipt(ids, mask, starts)
        self.assertEqual([result[k] for k in ("tokens", "anchors", "labels")], [8, 4, 6])
        self.assertEqual(len(result["sha256"]), 64)
        self.assertEqual(result, corpus.receipt(ids, mask, starts))
        self.assertNotEqual(result, corpus.receipt(ids, mask, starts.flip(0)))
        for i in (0, 3):
            other = ids.clone()
            other[0, i] += 1
            self.assertNotEqual(result, corpus.receipt(other, mask, starts))

    def test_invalid_starts_and_masks(self):
        mask = torch.tensor([[0, 1, 1, 0, 1, 1]])
        for bad in ([-1], [0], [2], [5], [1, 1], [1.0], []):
            with self.subTest(starts=bad), self.assertRaises(ValueError):
                corpus.windows(mask, torch.tensor(bad))
        for bad in (mask.float(), mask * 2, mask[0], mask[:, :2], mask.repeat(2, 1)):
            with self.assertRaises(ValueError):
                corpus.sample(bad, 0)
        with self.assertRaises(ValueError):
            corpus.windows(torch.ones((1, 514), dtype=torch.long), torch.arange(513))
