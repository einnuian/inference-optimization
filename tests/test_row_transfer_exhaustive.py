"""Check every single transfer by replaying the quartet from the start."""
from itertools import combinations_with_replacement, permutations, product
from unittest import TestCase

from training.reuse.quartet_width import Answer
from training.reuse.row_transfer import study


def answer(key, triples=()):
    # Width 64 always finishes, so the unrestricted oracle takes one visit.
    rows = [[1, a, a, b, b, c, c, len(triples)-i]
            for i, (a, b, c) in enumerate(triples)]
    return Answer(key, [[2.] + [0.5]*7 for _ in rows], rows, int(bool(rows)))


def shortest(rows):
    """Enumerate every width sequence until the owner finishes."""
    if not rows:
        return 0
    return 1 + min(shortest(rows[rows[0][col]:]) for col in (1, 3, 5))


def replay(group, edit=None):
    cursor = [0]*4
    trace = []
    while True:
        steps = {i: item.advance[cursor[i]][3] for i, item in enumerate(group)
                 if cursor[i] < len(item.advance)}
        if not steps:
            return trace, sum(map(len, trace))
        if edit and len(trace) == edit[0]:
            _, donor, receiver = edit
            steps[donor] = group[donor].advance[cursor[donor]][1]
            steps[receiver] = group[receiver].advance[cursor[receiver]][5]
        trace.append(steps)
        for i, step in steps.items():
            cursor[i] += step


class TestRowTransferExhaustive(TestCase):
    def check_group(self, group):
        result = study(group)
        base, active = replay(group)
        self.assertEqual((result.rounds, result.active), (len(base), active))
        visits = [shortest(item.advance) for item in group]
        self.assertEqual((result.floor_rounds, result.floor_active), (max(visits), sum(visits)))

        expected = []
        for t, steps in enumerate(base):
            for donor, receiver in permutations(steps, 2):
                edit = (t, donor, receiver)
                changed, visits_after = replay(group, edit)
                delta = sum(changed[t].values()) - sum(steps.values())
                expected.append((*edit, delta, len(base)-len(changed), active-visits_after))
        self.assertCountEqual(
            [(e.round, e.donor, e.receiver, e.tokens, e.rounds, e.active) for e in result.effects],
            expected,
        )

    def test_all_pairs_through_three_tokens(self):
        tables = []
        for n in range(1, 4):
            choices = [combinations_with_replacement(range(1, left+1), 3)
                       for left in range(n, 0, -1)]
            tables.extend(product(*choices))
        for left, right in product(tables, repeat=2):
            with self.subTest(left=left, right=right):
                self.check_group([answer(19), answer(7, left), answer(31), answer(5, right)])

    def test_four_owners_with_a_shortcut_after_a_smaller_step(self):
        # Only width 16 reaches the prefix where width 48 can finish in one visit.
        shortcut = [(1, 2, 3), (1, 1, 5)] + [(1, 1, 1)]*4
        self.check_group([answer(8, shortcut), answer(2, [(1, 1, 1)]*5),
                          answer(4, [(1, 1, 2), (1, 1, 1)]), answer(1, [(1, 1, 1)])])
