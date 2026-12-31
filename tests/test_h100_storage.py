import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.reuse import h100_storage as storage


HOME = Path("/home/abc123")
ROOT = HOME / "hpml-data"
EDU = Path("/insomnia001/depts/edu/users/abc123/hpml-baselines")
USER_ROW = "insomnia home USR 33549328 52428800 52428800 43984 none | 103124 153600 153600 20 none insomnia.ins"
EDU_ROW = "insomnia edu USR 299762560 0 0 0 none | 621680 0 0 0 none insomnia.ins"
FILESET_ROW = "insomnia FILESET 16048012128 16106127360 16106127360 27930208 none | 48418974 50000000 50000000 3166 none insomnia.ins"


def output(text):
    fields = "Filesystem type" if "FILESET" in text else "Filesystem Fileset type"
    columns = "KB quota limit in_doubt grace | files quota limit in_doubt grace Remarks"
    report = f"Block Limits | File Limits\n{fields} {columns}\n{text}\n"
    return subprocess.CompletedProcess([], 0, report, "")


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, HOME=str(HOME), USER="abc123"))
        account = SimpleNamespace(pw_name="abc123", pw_uid=os.getuid(), pw_dir=str(HOME))
        self.enterContext(patch.object(storage.pwd, "getpwuid", return_value=account))
        self.run_query = self.enterContext(patch.object(subprocess, "run"))
        self.run_query.return_value = output(USER_ROW + "\n" + EDU_ROW)
        self.disk = self.enterContext(patch.object(storage.shutil, "disk_usage"))
        self.disk.return_value.free = 10**12
        self.stats = self.enterContext(patch.object(os, "statvfs"))
        self.stats.return_value.f_favail = 10**7
        self.stats.return_value.f_files = 10**8
        self.links = {}
        self.enterContext(patch.object(Path, "resolve", autospec=True,
                                      side_effect=lambda path, strict: self.links.get(path, path)))
        self.enterContext(patch.object(Path, "is_dir", return_value=True))
        self.stat = self.enterContext(patch.object(Path, "stat"))
        self.stat.return_value.st_uid = os.getuid()
        self.lstat = self.enterContext(patch.object(Path, "lstat"))

    def test_home(self):
        self.lstat.side_effect = [FileNotFoundError(), FileNotFoundError(), None]
        evidence = storage.require_space(ROOT / "run" / "nested", 19287539712, 50456)
        self.assertEqual(evidence["available_bytes"], 19287539712)
        self.assertEqual(evidence["available_files"], 50456)
        self.assertEqual(json.loads(json.dumps(evidence)), evidence)
        self.stats.assert_called_once_with(ROOT)
        self.disk.assert_called_once_with(ROOT)
        self.assertEqual(self.run_query.call_args.args[0], [
            "/usr/lpp/mmfs/bin/mmlsquota", "-u", "abc123", "--block-size", "1K", "insomnia"])
        self.assertFalse(self.run_query.call_args.kwargs.get("shell"))

    def test_edu(self):
        self.run_query.side_effect = [output(USER_ROW + "\n" + EDU_ROW), output(FILESET_ROW)]
        evidence = storage.require_space(EDU / "run", 30909464576, 1577860)
        self.assertEqual(evidence["available_bytes"], 30909464576)
        self.assertEqual(evidence["available_files"], 1577860)
        self.assertEqual(self.run_query.call_args.args[0][1:], ["-j", "edu", "--block-size", "1K", "insomnia"])

    def test_enabled_edu_user_limits(self):
        row = "insomnia edu USR 300 320 340 10 none | 200 0 205 1 none insomnia.ins"
        self.run_query.side_effect = [output(row), output(FILESET_ROW)]
        evidence = storage.require_space(EDU / "run", 10240, 4)
        self.assertEqual(evidence["available_bytes"], 10240)
        self.assertEqual(evidence["available_files"], 4)

    def test_insufficient_space(self):
        for size, count in [(19287539713, 1), (1, 50457)]:
            with self.assertRaisesRegex(RuntimeError, "Insufficient storage"):
                storage.require_space(ROOT / "run", size, count)
        self.disk.return_value.free = 9
        self.stats.return_value.f_favail = 20
        for size, count in [(10, 1), (1, 21)]:
            with self.assertRaisesRegex(RuntimeError, "Insufficient storage"):
                storage.require_space(ROOT / "run", size, count)
        self.stats.return_value.f_favail = -1
        with self.assertRaisesRegex(RuntimeError, "Invalid filesystem"):
            storage.require_space(ROOT / "run", 1, 1)

    def test_query_failures(self):
        for problem in [OSError(), subprocess.CalledProcessError(1, []), subprocess.TimeoutExpired([], 30)]:
            self.run_query.side_effect = problem
            with self.assertRaisesRegex(RuntimeError, "Quota query failed"):
                storage.require_space(ROOT / "run", 1, 1)
        self.run_query.side_effect = None
        self.run_query.return_value = subprocess.CompletedProcess([], 0, USER_ROW, "warning")
        with self.assertRaisesRegex(RuntimeError, "diagnostics"):
            storage.require_space(ROOT / "run", 1, 1)

    def test_invalid_rows(self):
        for text in ["", EDU_ROW, USER_ROW + "\n" + USER_ROW, USER_ROW + "\nwarning",
                     USER_ROW.replace("43984", "-1"), USER_ROW.replace("43984", "10M"),
                     USER_ROW.replace("52428800", "0"), USER_ROW.replace("153600", "0"),
                     USER_ROW.replace("insomnia.ins", "other"), USER_ROW.replace("USR", "GRP"),
                     "Filesystem Fileset type MB_blocks\n" + USER_ROW]:
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                self.run_query.return_value = output(text)
                storage.require_space(ROOT / "run", 1, 1)
        for text in ["", EDU_ROW, FILESET_ROW + "\n" + FILESET_ROW, FILESET_ROW.replace("50000000", "0")]:
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                self.run_query.side_effect = [output(EDU_ROW), output(text)]
                storage.require_space(EDU / "run", 1, 1)

    def test_unsafe_paths_and_counts(self):
        self.links[ROOT / "escape"] = Path("/tmp/escape")
        for target in [Path("relative"), ROOT / ".." / "hpml-data" / "run",
                       ROOT / "escape", HOME / "hpml-data2" / "run", EDU.parent / "run"]:
            with self.assertRaises((ValueError, RuntimeError)):
                storage.require_space(target, 1, 1)
        for invalid in [False, True, -1, 1.5, "1"]:
            with self.assertRaises(ValueError):
                storage.require_space(ROOT / "run", invalid, 1)
            with self.assertRaises(ValueError):
                storage.require_space(ROOT / "run", 1, invalid)
        self.links[ROOT] = Path("/tmp")
        with self.assertRaises(RuntimeError):
            storage.require_space(ROOT / "run", 1, 1)
        self.links.clear()
        self.stat.return_value.st_uid = os.getuid() + 1
        with self.assertRaises(RuntimeError):
            storage.require_space(ROOT / "run", 1, 1)
        self.assertFalse(self.run_query.called)

    def test_home_alias_and_existing_root(self):
        alias = Path("/alias/home")
        self.links[alias] = HOME
        with patch.dict(os.environ, HOME=str(alias)):
            evidence = storage.require_space(alias / "hpml-data", 1, 1)
        self.assertEqual(evidence["folder"], str(ROOT))

    def test_account_mismatch(self):
        for env in [dict(USER="other"), dict(HOME="/other")]:
            with patch.dict(os.environ, env), self.assertRaises(RuntimeError):
                storage.require_space(ROOT, 1, 1)
        self.assertFalse(self.run_query.called)

    def test_missing_edu_user_and_negative_headroom(self):
        self.run_query.return_value = output(USER_ROW)
        with self.assertRaisesRegex(RuntimeError, "Missing quota"):
            storage.require_space(EDU, 1, 1)
        self.run_query.return_value = output(USER_ROW.replace("43984", "52428800"))
        with self.assertRaisesRegex(RuntimeError, "Insufficient storage"):
            storage.require_space(ROOT, 1, 1)

    def test_report_headers(self):
        live = ("insomnia FILESET 16047981184 16106127360 16106127360 28305616 none | "
                "48420009 50000000 50000000 2826 none insomnia.ins")
        users = output(USER_ROW + "\n" + EDU_ROW)
        self.run_query.side_effect = [users, output(live)]
        evidence = storage.require_space(EDU, 1, 1)
        self.assertEqual(evidence["available_files"], 1577165)
        self.assertEqual(evidence["available_bytes"], (16106127360 - 16047981184 - 28305616) * 1024)
        for text in [users.stdout.replace("KB", "MB"), USER_ROW, "warning\n" + users.stdout]:
            self.run_query.side_effect = [subprocess.CompletedProcess([], 0, text, "")]
            with self.assertRaises(RuntimeError):
                storage.require_space(ROOT, 1, 1)
