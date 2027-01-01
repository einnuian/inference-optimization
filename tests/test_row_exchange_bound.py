"""Compare search certificates with independent enumeration of joint choices."""
from functools import lru_cache
from itertools import permutations, product, combinations_with_replacement
from random import Random
from unittest import TestCase

from training.reuse.quartet_width import Answer
from training.reuse.row_exchange_bound import Owner, certify, optimum, remaining, replay


def group(*rows):
    return [Answer(i, [[1.]+[0.]*7 for _ in r],
                   [[1, a, a, b, b, c, c, c] for a,b,c in r], 0)
            for i, r in enumerate(rows)]


def brute(items):
    """Enumerate choices at every state without lower bounds or deduplicating actions."""
    @lru_cache(None)
    def solve(pos):
        live = [i for i in range(4) if pos[i] < len(items[i].advance)]
        if not live:
            return 0, 0
        options = []
        for d, r in [(-1,-1), *permutations(live, 2)]:
            end = list(pos)
            for i in live:
                k = 1 if i == d else 5 if i == r else 3
                end[i] += items[i].advance[pos[i]][k]
            options.append(solve(tuple(end)))
        return 1+min(x for x,_ in options), len(live)+min(y for _,y in options)
    return solve((0,)*4)


class TestBound(TestCase):
    def check(self, items):
        exact = brute(items)
        result = certify(items)
        self.assertEqual((result["rounds"]["rounds"], result["active"]["active"]), exact)
        for c, key in enumerate(("rounds", "active")):
            self.assertLessEqual(result["lower"][c], exact[c])
            self.assertLessEqual(exact[c], result["keep"][c])
            self.assertLessEqual(exact[c], result["rounds"][key])
            self.assertLessEqual(exact[c], result["active"][key])

    def test_every_two_step_quartet(self):
        options = [(), ((1, 1, 1),)] + [(t, (1, 1, 1))
                    for t in combinations_with_replacement((1, 2), 3)]
        for rows in product(options, repeat=4):
            self.check(group(*rows))

    def test_nonmonotone_longer_answers(self):
        rng = Random(1438)
        def draw():
            return [sorted(rng.choices(range(1, min(k, 5)+1), k=3))
                    for k in range(rng.randrange(11), 0, -1)]
        for _ in range(150):
            self.check(group(*(draw() for _ in range(4))))

    def test_tail_and_two_transfers(self):
        a = [(1,1,1)]*3
        b = [(1,1,2)]*4 + [(1,1,1)]
        owners = [Owner(i) for i in group(a, b, [], [])]
        self.assertEqual(remaining(owners, (0,)*4), ((3, 6), (5, 8)))
        for key in ("rounds", "active"):
            chosen = optimum(owners, key)
            self.assertEqual(len(chosen.transfers), 2)
            self.assertEqual(replay(owners, chosen.transfers), (3, 6))
            with self.assertRaisesRegex(RuntimeError, "limit"):
                optimum(owners, key, limit=1)
        for bad in (((0, 0, 0),), ((0, 2, 1),), ((3, 0, 1),), ((8, 1, 0),)):
            with self.assertRaises(ValueError):
                replay(owners, bad)
        self.assertEqual(remaining(owners, (3, 0, 0, 0)), ((5, 5), (5, 5)))

    def test_inputs(self):
        with self.assertRaises(ValueError):
            certify(group([], [], []))
        with self.assertRaises(ValueError):
            optimum([Owner(i) for i in group([], [], [], [])], "tokens")
        a = group([], [], [], [])
        a[0].advance.append([0]*8)
        with self.assertRaises(ValueError):
            certify(a)
