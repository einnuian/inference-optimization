"""Check the timing matrix and the link between training and inference records."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.reuse import verified_arms as models
from training.reuse import verified_panel as panel


class Design(unittest.TestCase):
    def test_pairs(self):
        arms = models.names("updates")
        self.assertEqual(arms[0], models.SERIAL)
        self.assertEqual(len(arms), 9)
        for delay, steps in (("control", (36, 72)), ("matched", (2304, 4608))):
            for n in steps:
                self.assertEqual([x.split("/")[1] for x in arms if x.startswith(f"{delay}-{n}/")],
                                 ["graph-7", models.TREE])
        data = dict(inputs=[[1]]*24, count=24, arms=arms, labels=list(map(str, range(24))))
        order = list(panel.prompt_order(data, 0))
        backward = list(panel.prompt_order(data, 1))
        self.assertEqual(len(order), 24*9)
        self.assertEqual([(i, a) for i, _, a in order], [(i, a) for i, _, a in reversed(backward)])

    def test_training_gpu_is_explicit(self):
        a = SimpleNamespace(root=Path("."), study=Path("private"),
                            match=Path("older"), control=Path("new"))
        def read(p):
            return {"signature": {"gpu": "H100-PCIe" if p.parent == a.match else "A6000"}}
        fake = dict(inputs=[[4, 5]], warm=[[1]], paths={"dspine": "test"})
        with (patch.object(panel, "requests", return_value=fake), patch.object(panel, "read", side_effect=read),
              patch.object(panel, "students", return_value=({}, {})),
              patch.object(panel, "sha_file", side_effect=lambda p: p.parent.name)):
            d = panel.plan(a, "updates", 24)
        self.assertEqual(d["training"], dict(matched=dict(gpu="H100-PCIe", receipt="older"),
                                             control=dict(gpu="A6000", receipt="new")))

    def test_location(self):
        a = SimpleNamespace(root=Path("."), control=Path("new"))
        meta = dict(epoch_files={"36": "abc", "72": "xyz"})
        with (patch.object(models, "read", return_value=meta),
              patch("training.reuse.update_records.history") as validate):
            for step in (36, 72):
                actual = models.location(a, f"control-{step}")
                self.assertEqual(actual, (a.control/f"fixed-{step:04d}.pt", f"prefix-control512-{step}",
                                          meta["epoch_files"][str(step)]))
            self.assertEqual(validate.call_count, 2)
            with self.assertRaises(ValueError):
                models.location(a, "control-35")
