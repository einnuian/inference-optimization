"""The deployment reader accepts the trainer's exact file format and provenance."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training.candidate_retention import write_json
from training.reuse import h100_candidate as hc, h100_state as st
from training.reuse.artifacts import digest
from training.reuse.compact import Compact


def results():
    return dict(first=[100, 128], both=[75, 124], mean=305/128, matched=305, possible=780,
                windows=128, distinct_blocks=89, width=7, panel_sha256=hc.PANEL,
                truth_sha256="e"*64, inference_rule="fresh seven-token greedy chain",
                reference="streamed greedy Qwen, capped at remaining response length or EOS")


class Candidate(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.spec = hc._signature("NVIDIA H100 PCIe")
        self.progress = dict(step=64, batches=[digest(i) for i in range(64)],
                             training_seconds=123., counts=dict(zip(st.FIELDS, hc.CHECKS[64][0])),
                             validations={str(n): results() for n in (0, 1, 8, 32, 64)})
        self.write()
        # Use the same reader for this artificial sequence with its own checksums.
        checks = {n: (counts, digest(self.progress["batches"][:n]))
                  for n, (counts, _) in hc.CHECKS.items()}
        self.enterContext(patch.dict(hc.CHECKS, checks))
        self.info = dict(name="fixed-00064.pt", bytes=136_600_000, sha256="a"*64)
        write_json(self.folder / "fixed-00064.json", self.info)
        header = dict(signature=self.spec, step=64, exposure=digest(self.progress["batches"]),
                      metrics=results())
        self.saved = dict(header=header, codes=None, model={})

    def write(self):
        write_json(self.folder / "exposure.json", dict(signature=self.spec, progress=self.progress,
                                                       progress_sha256=digest(self.progress)))

    def test_exact_model_freeze_and_read(self):
        with torch.device("meta"):
            model = Compact().bfloat16()
        model.to_empty(device="cpu")
        with torch.no_grad():
            for i, param in enumerate(model.parameters()):
                param.fill_(i/32)
        update = SimpleNamespace(weights=dict(model.named_parameters()),
                                 codes=None, candidate_bytes=145_000_000)
        (self.folder / "fixed-00064.json").unlink()
        with patch.object(st, "require_space"):
            info = st.freeze(self.folder, self.spec, self.progress, update)
        self.progress["step"] += 1
        self.progress["batches"].append(digest(64))
        self.write()
        loaded, report = hc.load_candidate(self.folder, 64, expected_sha=info["sha256"])
        self.assertEqual(report["step"], 64)
        self.assertFalse(loaded.training)
        self.assertEqual(sum(p.numel() for p in loaded.parameters()), 68_254_720)
        for left, right in zip(model.parameters(), loaded.parameters(), strict=True):
            self.assertTrue(torch.equal(left, right))
            self.assertFalse(right.requires_grad)
        with (self.folder / info["name"]).open("r+b") as f:
            f.write(b"BAD!")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            hc.load_candidate(self.folder, 64)

    def test_rejects_wrong_run_or_displaced_milestones(self):
        with self.assertRaisesRegex(ValueError, "milestone"):
            hc.load_candidate(self.folder, 4608)
        with self.assertRaisesRegex(ValueError, "published"):
            hc.load_candidate(self.folder, 256)
        for key in ("method", "seed", "release", "validation", "target", "corpus", "gpu"):
            with self.subTest(key=key), patch.dict(self.spec, {key: "incorrect"}):
                self.write()
                with self.assertRaises(ValueError):
                    hc.load_candidate(self.folder, 64)

    def test_metrics_and_trajectory(self):
        for change in (dict(panel_sha256="0"*64), dict(first=[129, 128]), dict(matched=400),
                       dict(both=[105, 128]), dict(width=6), dict(possible=950)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                hc._validate_result(dict(results(), **change))
        hc._validate_result(dict(results(), first=[0, 128], both=[0, 128], matched=0, mean=0))
        self.progress["batches"][1] = digest("other")
        self.write()
        with self.assertRaisesRegex(ValueError, "exposure|Exposure"):
            hc.load_candidate(self.folder, 64)

    def test_wrong_snapshot(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            hc.load_candidate(self.folder, 64, expected_sha="b"*64)
        with patch.object(st, "load_verified", return_value=self.saved):
            with self.assertRaisesRegex(ValueError, "22-tensor"):
                hc.load_candidate(self.folder, 64)
            for key, value in (("step", 256), ("exposure", "0"*64), ("metrics", {})):
                with self.subTest(key=key), patch.dict(self.saved["header"], {key: value}):
                    with self.assertRaisesRegex(ValueError, "disagree"):
                        hc.load_candidate(self.folder, 64)
        write_json(self.folder / "fixed-00064.json", dict(self.info, name="resume-a.pt"))
        with self.assertRaisesRegex(ValueError, "pinned"):
            hc.load_candidate(self.folder, 64)

    def test_completion_required_for_final_weights(self):
        with patch.object(hc, "_progress", return_value=(self.spec, self.progress)):
            final = dict(self.info, name="fixed-23380.pt")
            write_json(self.folder / "fixed-23380.json", final)
            with self.assertRaises(FileNotFoundError):
                hc.load_candidate(self.folder, 23380)
            write_json(self.folder / "trained.json", {"candidate": self.info})
            with self.assertRaisesRegex(ValueError, "completion"):
                hc.load_candidate(self.folder, 23380)
