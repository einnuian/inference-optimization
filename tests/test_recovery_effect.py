"""Check exact accounting when longer advances move a later proposal."""
from itertools import product
from unittest import TestCase

from training.reuse.extension import visits
from training.reuse.recovery_effect import account, remaining


class TestRecoveryEffect(TestCase):
    def test_longer_can_add_work(self):
        baseline = [1,5,1,1,1,1]
        changed = [2,5,1,1,1,1]
        result = account(baseline,changed)
        self.assertEqual(result["changes"]["longer_add"],1)
        self.assertEqual(result["saved"],-3)
        self.assertEqual(account(changed,baseline)["changes"]["shorter_save"],1)
        self.assertEqual(account(changed,baseline)["saved"],3)

    def test_enumerated_paths(self):
        for n in range(6):
            options = list(product(*[range(1,1+min(3,n-i)) for i in range(n)]))
            for baseline in options:
                for candidate in options:
                    row = account(baseline,candidate)
                    self.assertEqual(row["saved"],len(visits(baseline))-len(visits(candidate)))
                    self.assertEqual(sum(x for k,x in row["changes"].items() if k.endswith("_saved")),
                                     row["saved"])
                    self.assertEqual(sum(x for k,x in row["changes"].items() if not k.endswith("_saved")),
                                     len(visits(candidate)))

    def test_check_unvisited_starts(self):
        for path in ([2,0],[2,2],[2,True],[2,1.]):
            with self.assertRaises(ValueError):
                remaining(path)
            with self.assertRaises(ValueError):
                account([2,1],path)
        with self.assertRaises(ValueError):
            account([1],[2,1])
