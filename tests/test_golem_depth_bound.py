"""Enumerate short services to check the direction and sharpness of the call bounds."""
from copy import deepcopy
from itertools import product
from unittest import TestCase

from training.reuse.golem_depth_bound import identical, minimum


def waves(service, width):
    active, todo = [], list(reversed(service))
    r = 0
    while todo or active:
        while todo and len(active) < width:
            n = todo.pop()
            if n:
                active.append(n)
        if active:
            active = [x-1 for x in active if x > 1]
            r += 1
    return r


class MinimumCalls(TestCase):
    def test_exhaustive(self):
        for width in (1, 2, 4):
            for lengths in product(range(1, 6), repeat=4):
                for depth in (0, 1, 3):
                    row = minimum(lengths, depth, width)
                    work = [len(range(1, n, depth+1)) for n in lengths]
                    groups = [work[i:i+width] for i in range(0, 4, width)]
                    self.assertEqual(row["fixed"], sum(map(max, groups)))
                    self.assertEqual(row["visits"], sum(row[f"at_least_{k}"] for k in range(1, width+1)))
                    self.assertEqual(row["forward"], waves(work, width))
                    self.assertEqual(row["reverse"], waves(work[::-1], width))
                    self.assertLessEqual(row["any_order_floor"], min(row["forward"], row["reverse"]))
                    for i in range(len(work)):
                        other = work.copy()
                        other[i] += 1
                        self.assertLessEqual(row["forward"], waves(other, width))

    def test_fixed_examples(self):
        self.assertEqual(minimum([1, 1, 1, 1], 7)["fixed"], 0)
        result = minimum([1, 8, 9, 10], 7)
        self.assertEqual((result["visits"], result["fixed"]), (4, 2))
        for lengths, d, w in (([], 7, 4), ([2], 1, 2), ([1], -1, 1), ([False], 1, 1),
                              ([1], True, 1), ([0], 0, 1), ([1], 0, 0)):
            with self.assertRaises(ValueError):
                minimum(lengths, d, w)

    def test_same_reference(self):
        data = dict(inputs=[[101], [102]], labels=["a", "b"], count=2, eos=[3], cap=3)
        first = dict(indices=[0, 1], ids=[[3], [4, 5, 6]])
        again = dict(indices=[1, 0], ids=[[4, 5, 6], [3]])
        measurements = [(data, [first, again]), (data, [again])]
        self.assertEqual(identical(measurements), [1, 3])
        for ids in ([], [[4], [3]], [[3, 3], [3]], [[4, 5, 7], [3]], [[4, 5, 6], []]):
            with self.assertRaises(ValueError):
                identical([measurements[0], (data, [dict(again, ids=ids)])])
        for k, v in (("inputs", [[102], [101]]), ("eos", [3, 8]), ("cap", 2), ("labels", ["a", "a"])):
            changed = deepcopy(measurements)
            changed[1] = dict(data, **{k: v}), [again]
            with self.assertRaises(ValueError):
                identical(changed)
        with self.assertRaises(ValueError):
            identical([(data, [again])])
