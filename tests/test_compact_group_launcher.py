"""Exercise the Compact launcher with a simulated Slurm allocation on CPU."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import test_tile_launcher

SCRIPT = Path(__file__).resolve().parents[1] / "training/reuse/compact_group_study.sbatch"


class CompactGroupLauncher(TestCase):
    def test_syntax_and_allocation(self):
        with patch.object(test_tile_launcher, "SCRIPT", SCRIPT):
            test_tile_launcher.TileLauncher().test_syntax_and_allocation()

    def test_guards(self):
        guard = test_tile_launcher.TileLauncher().check_guards
        with patch.object(test_tile_launcher, "SCRIPT", SCRIPT):
            for args in ((), ("4", "p"), ("4", "", "m"), ("4", "p", ""), ("4", "p", "m", "pilot"),
                         ("24", "p", "m"), ("24", "p", "m", ""), ("192", "p", "m"), ("8", "p", "m")):
                with self.subTest(args=args):
                    self.assertIn("Usage", guard(*args).stderr)
            for args in (("4", "p", "m"), ("24", "p", "m", "pilot dir")):
                for visible, allocated in (("", "1"), ("0,1", "1"), ("0", "2")):
                    self.assertIn("one visible GPU", guard(*args, visible=visible, allocated=allocated).stderr)
                for device in ("NVIDIA H100 NVL", "NVIDIA H100 PCIe", "NVIDIA L40\nNVIDIA A100"):
                    self.assertIn("Select an A6000", guard(*args, device=device).stderr)
                for device in ("NVIDIA RTX A6000", "NVIDIA L40", "NVIDIA L40S"):
                    self.assertIn("HPML_VERIFIED_ROOT", guard(*args, device=device).stderr)

    def test_private_runs_and_staging(self):
        home = Path(self.enterContext(TemporaryDirectory())).resolve()
        release = "b"*40
        source, runs = home/"source"/release, home/"runs"/release
        panel, match, pilot = home/"test panel", home/"test match", runs/"test pilot"
        scratch = home/"slurm-job-123"
        for folder in (source, panel, match, pilot, scratch):
            folder.mkdir(parents=True)
        for path in (panel/"panel.json", match/"trained.json", match/"fixed-4608.pt", pilot/"complete.json"):
            path.write_text("fixture")
        env = dict(PATH="/usr/bin:/bin", TMPDIR=str(scratch), HPML_VERIFIED_ROOT=str(home),
                   HPML_TRAIN_ROOT=str(home), SLURM_JOB_ID="123", SLURM_RESTART_COUNT="2",
                   CUDA_VISIBLE_DEVICES="0", SLURM_GPUS_ON_NODE="1")
        # Substitute only the cluster scratch prefix and interpreter. Record argument boundaries.
        script = SCRIPT.read_text().replace("/local/slurm-job-", '"$HPML_VERIFIED_ROOT"/slurm-job-')
        script = script.replace('python="$root/envs/baselines-torch291-cu126/bin/python"', 'python=record')
        mocks = r"""
nvidia-smi() { echo "NVIDIA L40S"; }
sha256sum() { [[ "$*" == "--check --quiet release.sha256" && -s release.sha256 ]]; }
record() { printf '%s\n' CALL "$@"; }
"""

        def launch(count, *extra):
            result = subprocess.run(["bash", "-c", mocks+script, str(SCRIPT), count, panel, match, *extra],
                                    cwd=source, env=env, capture_output=True, text=True)
            self.assertEqual(list(scratch.iterdir()), [])
            return result

        self.assertNotEqual(launch("4").returncode, 0)
        (source/"release.sha256").write_text("fixture")
        self.assertNotEqual(launch("24", source).returncode, 0)
        (source/"complete.json").write_text("fixture")
        self.assertNotEqual(launch("24", source).returncode, 0)
        env["TMPDIR"] = str(home)
        self.assertNotEqual(launch("4").returncode, 0)
        env["TMPDIR"] = str(scratch)
        for count, extra in (("4", []), ("24", [pilot])):
            result = launch(count, *extra)
            self.assertEqual(result.returncode, 0, result.stderr)
            _, tests, stage, measure = result.stdout.split("CALL\n")
            self.assertIn("test_compact_group_launcher", tests.splitlines())
            inputs = stage.splitlines()[-1]
            self.assertEqual(Path(inputs).parent.parent, scratch)
            self.assertEqual(stage.splitlines(), ["-B", "-S", "training/reuse/stage_teacher.py", str(home), inputs])
            out = runs/f"compact-group-{count}-L40S-123-2"
            expected = ["-B", "-m", "training.reuse.compact_group_study", "measure", "--root", inputs,
                        "--study", str(panel), "--match", str(match), "--count", count, "--gpu", "L40S",
                        "--out", str(out)]
            self.assertEqual(measure.splitlines(), expected + (["--pilot", str(pilot)] if extra else []))
            out.mkdir()
            repeat = launch(count, *extra)
            self.assertNotEqual(repeat.returncode, 0, repeat.stderr)
