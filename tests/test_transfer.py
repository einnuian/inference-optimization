from types import SimpleNamespace
import unittest

import torch

from training.reuse.transfer import additional, attach


class Transfer(unittest.TestCase):
    def test_exclude_first_example_per_source(self):
        rows = [(f"{i}/example/{j}", j) for j in range(3) for i in range(10)]
        self.assertEqual(additional(rows), rows[10:])
        with self.assertRaises(ValueError):
            additional(rows[1:])
        with self.assertRaises(ValueError):
            additional(rows[:10]+rows[20:]*2)

    def test_protected_prefix_supplies_the_seventh_guess(self):
        head = SimpleNamespace(markov_head_type="vanilla", compute_step_bias=lambda tok, _:
                               torch.nn.functional.one_hot((tok+1) % 17, 17).float())
        original = torch.arange(7)[None]
        tail = torch.zeros((1, 8, 17))
        ids = attach(SimpleNamespace(markov_head=head), original, tail)
        self.assertEqual(ids.tolist(), [list(range(15))])
        tail[:, 0, 16] = 3
        ids = attach(SimpleNamespace(markov_head=head), original, tail)
        self.assertEqual(ids.tolist(), [list(range(7))+[16]+list(range(7))])
        ids = attach(SimpleNamespace(markov_head=None), original, tail)
        self.assertEqual(ids.tolist(), [list(range(7))+[16]+[0]*7])
