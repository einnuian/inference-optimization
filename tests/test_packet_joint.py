"""Verify common device identity, execution order and frozen prompts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from training.reuse import packet_joint as j


class Joint(TestCase):
    def test_read_only_verification(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = dict(totals=[dict(rows=42)], comparisons=[dict(speed=1.)])
            meta = dict(children=["one", "two"])
            j.tables(root, data, meta, False)
            original = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.iterdir()}
            j.tables(root, data, meta, True)
            with self.assertRaises(FileExistsError):
                j.tables(root, data, meta, False)
            with self.assertRaisesRegex(ValueError, "receipt"):
                j.tables(root, data, dict(children=[]), True)
            data["totals"][0]["rows"] = 17
            with self.assertRaisesRegex(ValueError, "totals"):
                j.tables(root, data, meta, True)
            self.assertEqual(original, {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.iterdir()})

    def test_relocating_a_private_copy_preserves_receipts(self):
        paths = dict(target="/shared/"+j.TARGET, dspine="/released/dspine")
        data = dict(paths=paths, inputs=[[1], [2]])
        temp = j.relocate(data, "/private/"+j.TARGET)
        self.assertEqual(data["paths"]["target"], "/shared/"+j.TARGET)
        self.assertEqual(temp["paths"]["dspine"], paths["dspine"])
        self.assertNotEqual(j.digest(data), j.digest(temp))
        self.assertEqual(j.relocate(temp, paths["target"]), data)
        with self.assertRaises(ValueError):
            j.relocate(data, "/another/revision")

    def test_ownership(self):
        devices = []
        for i, (name, phase) in enumerate(j.schedule()):
            devices.append(dict(method=name if phase is not None else "development-groups",
                                phase=phase, begin_ns=10*i+1, end_ns=10*i+8, gpu=j.GPUS["L40S"],
                                slurm="123", uuid="abc", host="server", driver="5", release="x", target="q"))
        self.assertEqual(j.check_owner(devices, "L40S")["uuid"], "abc")
        for key, bad in (("gpu", j.GPUS["H100"]), ("uuid","def"), ("driver", "4"), ("phase", 1),
                         ("begin_ns", 2), ("target", "b")):
            wrong = deepcopy(devices)
            wrong[1][key] = bad
            with self.assertRaises(ValueError):
                j.check_owner(wrong, "L40S")
        with self.assertRaises(ValueError):
            j.check_owner(devices[::-1], "L40S")

    def test_design(self):
        req = dict(paths={"target": "qwen"}, labels=list("abcd"), inputs=[[1],[2],[3],[4]],
                   warm=[[5],[6]], cap=2048, eos=[99], count=4, overlap="abc")
        args = SimpleNamespace(root=None, study=None, count=4, profile="joint", mirrored=True)
        expected = deepcopy(req)
        with mock.patch.object(j, "requests", return_value=expected), \
                mock.patch.object(j, "register", return_value=(req, None)):
            plan = j.design(args)
            self.assertEqual(plan["native"], list(j.NATIVE))
            req["inputs"].reverse()
            with self.assertRaises(ValueError):
                j.design(args)
        self.assertEqual(len(j.METHODS_ALL), 11)
        self.assertEqual(j.sequence_file().splitlines()[4], "controlled\t-")
        self.assertTrue(all(x in j.METHODS_ALL and y in j.METHODS_ALL for x, y in j.PAIRS))
