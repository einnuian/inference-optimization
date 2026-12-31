"""Check the tile launcher's allocation and argument guards on a CPU."""
from pathlib import Path
import subprocess
from unittest import TestCase

SCRIPT = Path(__file__).resolve().parents[1] / "training/reuse/golem_tiles.sbatch"


class TileLauncher(TestCase):
    def check_guards(self, *args, device="NVIDIA L40S", visible="0", allocated="1"):
        # Leave HPML_VERIFIED_ROOT unset so accepted arguments stop before file access.
        return subprocess.run(
            ["bash", "-c", 'nvidia-smi() { echo "$DEVICE"; }; source "$0"', str(SCRIPT), *args],
            env={"PATH": "/usr/bin:/bin", "DEVICE": device, "CUDA_VISIBLE_DEVICES": visible,
                 "SLURM_GPUS_ON_NODE": allocated},
            capture_output=True, text=True,
        )

    def test_syntax_and_allocation(self):
        subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
        lines = SCRIPT.read_text().splitlines()
        for setting in ("partition=short", "qos=free", "nodes=1", "ntasks=1", "gres=gpu:1",
                        "constraint=A6000|l40|l40s"):
            self.assertIn("#SBATCH --" + setting, lines)

    def test_reject_unsupported_modes_and_missing_or_extra_arguments(self):
        for args in ((), ("4",), ("24", ""), ("measure", "panel"), ("verify", "panel"),
                     ("8", "panel"), ("32", "panel"), ("4", "panel", "--gpu")):
            with self.subTest(args=args):
                result = self.check_guards(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Usage", result.stderr)

    def test_reject_unavailable_or_multiple_gpus(self):
        for visible, allocated in (("", "1"), ("-1", "1"), ("0,1", "1"), ("0", "2")):
            with self.subTest(visible=visible, allocated=allocated):
                result = self.check_guards("4", "panel", visible=visible, allocated=allocated)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("one visible GPU", result.stderr)

    def test_reject_unsupported_devices(self):
        for device in ("NVIDIA H100 PCIe", "NVIDIA H100 NVL", "NVIDIA A100", "NVIDIA L40\nNVIDIA H100 NVL"):
            with self.subTest(device=device):
                result = self.check_guards("24", "panel", device=device)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Select an A6000", result.stderr)

    def test_supported_runs_require_private_source(self):
        for count in ("4", "24"):
            for device in ("NVIDIA RTX A6000", "NVIDIA L40", "NVIDIA L40S"):
                with self.subTest(count=count, device=device):
                    result = self.check_guards(count, "panel with spaces", device=device)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("HPML_VERIFIED_ROOT", result.stderr)
