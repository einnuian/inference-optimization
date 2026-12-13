"""Test the actual driver and the allowed non-H100 batch entry points."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.reuse.artifacts import read
from training.reuse.paired_panel import main

ROOT = Path(__file__).resolve().parents[1]


class PairDriver(unittest.TestCase):
    def test_mirrored_engine_file(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"output"
            args = ["paired_panel", "prepare", "--gpu", "L40", "--root", tmp, "--study", tmp,
                    "--out", str(folder), "--profile", "dspine-width", "--mirrored", "--count", "8"]
            with patch("sys.argv", args), patch("training.reuse.paired_benchmark.requests",
                                                return_value={"profile": "dspine-width"}):
                main()
            self.assertEqual(read(folder/"requests.json")["pairs"], [[0, 1], [2, 3], [4, 5], [6, 7]])
            self.assertEqual((folder/"schedule.tsv").read_text().splitlines(),
                             ["sglang/target\t0", "sglang/dspine\t0", "controlled\t-",
                              "sglang/dspine\t1", "sglang/target\t1"])

    def test_shell_argument_filter_before_device_access(self):
        script = ROOT/"training/reuse/native.sbatch"
        subprocess.run(["bash", "-n", script], check=True)
        text = script.read_text()
        self.assertIn("#SBATCH --constraint=A6000|l40|l40s", text)
        self.assertIn('training.reuse.$program', text)
        parse = text.split('test -s "$panel/panel.json"')[0]+"\necho $program\n"
        with TemporaryDirectory() as tmp:
            Path(tmp, "sha256").write_text("pending")
            for prefix, allowed in ((["--pairs", "width", "8", tmp], True),
                    (["--pairs", "--mirrored", "dspine-width", "24", tmp, tmp], True),
                    (["--pairs", "dspine-width", "8", tmp, tmp], False),
                    (["--pairs", "--mirrored", "width", "8", tmp], False),
                    (["--pairs", "width", "30", tmp], False),
                    (["--pairs", "depth", "8", tmp], False), (["depth", "8", tmp], True)):
                result = subprocess.run(["bash", "-c", parse, "bash", *prefix],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, allowed)
                if allowed:
                    name = "paired_panel" if prefix[0] == "--pairs" else "native_panel"
                    self.assertEqual(result.stdout.strip(), name)
