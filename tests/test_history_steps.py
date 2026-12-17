"""Check the first differing step and isolate changes in committed entries."""
from unittest import TestCase

import torch

from training.reuse.history_steps import differences, schedules


class HistoryTests(TestCase):
    def test_only_change_last_update(self):
        old = dict(original=[3, 3, 4], suffix=[4, 2, 4])
        new = dict(original=[3, 3, 3, 1], chain=[2, 3, 5])
        step, visits = schedules(old, new)
        self.assertEqual(step, 2)
        self.assertEqual(visits["lookup"], [0, 3, 4, 6])
        self.assertEqual(visits["ranking"], [0, 2, 3, 5, 6])
        self.assertEqual(visits["single"], [0, 3, 6])
        self.assertEqual(visits["lookup_one_more"], [0, 3, 4, 5, 6])
        self.assertEqual(visits["ranking_one_less"], [0, 2, 3, 6])
        self.assertEqual(visits["lookup_repeat"], visits["lookup"])
        for wrong in (old, dict(original=[4, 5]), dict(new, chain=[10, 0])):
            with self.assertRaises(ValueError):
                schedules(old, wrong)

    def test_elements_and_rows(self):
        a = torch.ones(1, 2, 3, 8)
        b = a.clone()
        b[:, :, 1, 1] = 2.
        self.assertEqual(differences([a, b], [b, a]), dict(cache_elements=4, cache_rows=2, max_abs=1.))
        for bad in ([], [a[:, :, :-1]], [a*float("nan")]):
            with self.assertRaises(ValueError):
                differences([a], bad)
