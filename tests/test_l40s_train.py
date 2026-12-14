"""Exercise resume, data identity, scheduling and staged execution on CPU."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from training.reuse import l40s_train as launch


class Trainer(unittest.TestCase):
    def test_limits_and_stages(self):
        self.assertEqual(launch.phases("eagle4"), ("eagle4", "eagle4_head"))
        self.assertEqual(len(launch.PLAN), 7)
        for key, cfg in launch.PLAN.items():
            if key != "eagle4":
                self.assertEqual(launch.phases(key), (key,))
            if key in ("compact", "dspine"):
                self.assertEqual((cfg.limit, cfg.batch, cfg.epochs), (3072, 112, 6))
            elif key in ("dspark", "eagle3"):
                self.assertEqual((cfg.limit, cfg.batch, cfg.epochs), (4096, 512, 10))
            elif key == "peagle":
                self.assertEqual((cfg.limit, cfg.epochs), (8192, 5))
            else:
                self.assertEqual((cfg.limit, cfg.epochs), (4096, 1))
        self.assertNotEqual(launch.PLAN["compact"].seed, launch.PLAN["dspine"].seed)

    def test_deterministic_epoch_and_resume(self):
        a = launch.epoch_order(97, 2)
        self.assertEqual(sorted(a), list(range(97)))
        self.assertTrue(np.array_equal(a, launch.epoch_order(97, 2)))
        self.assertFalse(np.array_equal(a, launch.epoch_order(97, 3)))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.pt"
            launch.atomic_save(path, dict(signature={"seed": 43}, step=12, model=torch.tensor([31])))
            self.assertEqual(launch.restore(path, {"seed": 43})["step"], 12)
            with self.assertRaises(ValueError):
                launch.restore(path, {"seed": 42})

    def test_corpus_unpack_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            np.save(folder / "counts.npy", np.arange(10))
            np.save(folder / "index-4096.npy", np.array([[0, 16, 77, 1, 0]]))
            np.array([0, 12] + [-1, -2]*7, dtype="<i4").tofile(folder / "tokens.bin")
            inv = dict(target=launch.TARGET, parser=launch.PARSER, source=dict(reference=launch.LEDGER),
                       limits={"4096": {"conversations": 1}},
                       files={p.name: launch.sha_file(p) for p in folder.iterdir()})
            (folder / "manifest.json").write_text(json.dumps(inv))
            data = launch.Corpus(folder, 4096)
            ids, mask = data.row(0, torch.device("cpu"))
            self.assertEqual(ids.tolist(), [[0, 12] + [0, 1]*7])
            self.assertEqual(mask.tolist(), [[0, 0] + [1]*14])
            (folder / "tokens.bin").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                launch.Corpus(folder, 4096)
