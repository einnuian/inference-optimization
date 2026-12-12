from copy import deepcopy
import unittest

from training.reuse.history_summary import CAPS, RULES, index, summary


class TestHistorySummary(unittest.TestCase):
    def setUp(self):
        self.control = [dict(depth="11", proposal="recursive", method="chain", starts=127,
                             prompt=i+1, rounds=30) for i in range(30)]
        self.trials = [dict(depth="11", method=rule, starts=127, k=k, prompt=i+1, available=10,
                            rounds=rounds, size=rounds*k)
                       for k in CAPS for rule in RULES for i in range(30)
                       for rounds in [30-int(rule == "rejected" and i % 10 == 2)]]

    def test_keep_each_set_of_three_together(self):
        base, counts = index(self.control, self.trials[::-1])
        result = next(summary(base, counts))
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (3, 27, 0))
        self.assertEqual((result["first_ten"], result["other_twenty"]), (1, 2))
        self.assertEqual((result["improved_groups"], result["tied_groups"]), (1, 9))
        self.assertEqual((result["low_pct"], result["omit_low_pct"]), (0, 0))

    def test_malformed_inputs_stop_the_comparison(self):
        for changed in (dict(starts=126), dict(rounds=0), dict(size=1), dict(method="other"),
                        dict(available=128), dict(depth="7"), dict(prompt=31), dict(k=512)):
            trial = deepcopy(self.trials)
            trial[0].update(changed)
            with self.assertRaises(ValueError):
                index(self.control, trial)
        for control, trial in ((self.control[:-1], self.trials), (self.control, self.trials[:-1]),
                               (self.control*2, self.trials), (self.control, self.trials*2)):
            with self.assertRaises(ValueError):
                index(control, trial)
