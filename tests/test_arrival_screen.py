"""Conserve rounds, served work, waiting time and response completion under refill."""
from types import SimpleNamespace
from unittest import TestCase, mock

from test_hardware_width import draft
from training.reuse import arrival_screen as admission
from training.reuse.hardware_width import SCHEDULES


class Admission(TestCase):
    def test_refill(self):
        group = [draft(i, n) for i,n in enumerate((4, 4, 4, 20, 4, 4, 4, 4))]
        fixed = admission.drain(group, SCHEDULES["fixed32"])
        self.assertEqual([fixed[f"live_{j}"] for j in (4,3,2,1)], [2,0,1,2])
        self.assertEqual((fixed["rows"], fixed["active"], fixed["wait"], fixed["completion"]),
                         (384, 12, 5, 17))
        changed = admission.drain(group, SCHEDULES["last64"])
        self.assertEqual((changed["rounds"], changed["active"], changed["rows"]), (4,11,384))

    def test_instant(self):
        group = [draft(i, 0) for i in range(8)]
        self.assertEqual(admission.drain(group, SCHEDULES["last48"])["completion"], 0)
        group[6] = draft(6, 12)
        self.assertEqual(admission.drain(group, SCHEDULES["last48"])["live_1"], 2)
        with self.assertRaises(ValueError):
            admission.drain(group[:5], SCHEDULES["fixed8"])
        with self.assertRaises(ValueError):
            admission.drain(group, (16,48,48,32))

    def test_rotations(self):
        x = [SimpleNamespace(key=i, limits={"original":(i+3)//4}) for i in range(24)]
        with mock.patch.object(admission,"compile_answer",side_effect=lambda a:draft(a.key,a.key)):
            actual = list(admission.replays(x))
            self.assertEqual(len(actual), 12*4*len(SCHEDULES))
            for size in (4,8,12,24):
                parts = [r for r in actual if r["schedule"]=="fixed32" and r["arrivals"]==size]
                self.assertEqual(len(parts), 12)
                if size==4:
                    self.assertTrue(all(not r["wait"] for r in parts))
                else:
                    self.assertTrue(all(r["wait"]>0 for r in parts))
            with self.assertRaises(ValueError):
                list(admission.replays(x[:-1]))
