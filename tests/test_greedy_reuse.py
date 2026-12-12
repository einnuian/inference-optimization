"""Exercise replay, shifted suffix alignment and greedy verification without a GPU."""
from itertools import product
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import torch

from training.reuse.decode import Block, decide, decode_head, reuse, generate, ParallelDraft
from training.reuse.pilot import replay


class Bias:
    markov_head_type = "vanilla"

    def compute_step_bias(self, ids, hidden):
        return torch.nn.functional.one_hot((ids+1) % 5, 5).float() * 1.5


class Cache:
    def __init__(self):
        self.n = 0

    def get_seq_length(self):
        return self.n

    def crop(self, n):
        assert 0 <= n <= self.n
        self.n = n


class MiniTarget:
    def __call__(self, input_ids, position_ids, past_key_values, **kwargs):
        assert position_ids[0, 0] == past_key_values.n
        past_key_values.n += input_ids.size(1)
        out = torch.nn.functional.one_hot((input_ids + 1) % 5, 5).float()
        return NS(logits=out, hidden_states=(out, out))


class MiniDraft:
    target_layer_ids = [0]
    mask_token_id = 0
    markov_head = Bias()

    def compute_logits(self, h):
        # Deliberately miss each first proposal. Later slots often rejoin.
        base = torch.zeros_like(h)
        base[:, 0, 0] = 4
        base[:, 1, 4] = 2
        return base


def backbone(model, *, draft_input_ids, past_key_values_draft, target_hidden_states, start, **kwargs):
    assert past_key_values_draft.n + target_hidden_states.size(1) == start
    past_key_values_draft.n = start
    return torch.zeros(1, draft_input_ids.size(1), 5)


class TestReuse(unittest.TestCase):
    def test_verifier_all_prefix_lengths_stops_caps(self):
        for k in range(1, 8):
            truth = list(range(k+1))
            for accepted, stop, cap in product(range(k+1), range(k+2), range(1, k+3)):
                guesses = truth[:accepted] + [99] * (k-accepted)
                n = min(accepted+1, stop+1, cap)
                self.assertEqual(decide(guesses, truth, {stop}, cap),
                                 (min(n, accepted), n, stop < n))

    def test_rejoin_is_exact_with_frozen_rows(self):
        rng = torch.Generator().manual_seed(23)
        counts = [0, 0]
        model = MiniDraft()
        for _ in range(100):
            base = torch.randn(1, 7, 5, generator=rng)
            ids = decode_head(model, base, torch.tensor([2]))
            p = ids[0].tolist()
            for d in range(1, 8):
                anchor = (ids[:, d-1:d]+1) % 5
                truth = p[:d-1] + [anchor.item()] + p[d:] + [4]
                args = (Block(ids, base), d, anchor, truth, p)
                joined = reuse(model, "supported", *args)
                redo = reuse(model, "repair", *args)
                if d == 7:
                    self.assertIsNone(redo)
                    continue
                self.assertEqual(redo.ids.size(1), 7-d)
                if d <= 3:
                    self.assertEqual(joined is not None, bool(redo.ids[0, 0] == ids[0, d]))
                    counts[int(joined is not None)] += 1
                if joined:
                    self.assertTrue(torch.equal(joined.ids, redo.ids))
                    self.assertIsNone(joined.base)
                    self.assertIsNone(reuse(model, "supported", joined, 1, anchor, truth, p[d:]))
        self.assertTrue(min(counts) > 0)

    def test_cache_catchup_and_eos(self):
        fake = {"transformers": NS(DynamicCache=Cache),
                "deepspec.eval.dspark.draft_ops": NS(forward_dspark_draft_block=backbone)}
        with patch.dict(sys.modules, fake):
            for cap, eos in product([1, 2, 7, 8, 13, 31], [{0}, {1, 4}, {3}, set()]):
                args = (MiniTarget(), torch.tensor([[3, 0]]))
                gold = generate(*args, None, cap, eos)[0]
                self.assertEqual(gold, generate(*args, None, cap, eos, shape_control=7)[0])
                for rule in ("fresh", "copy", "repair", "supported", "agreement", "rejoin"):
                    ids, events = generate(*args, ParallelDraft(MiniDraft(), rule), cap, eos, audit=True)
                    self.assertEqual(gold, ids)
                    replay(events, ids, eos, cap)
                    if cap == 31 and not eos and rule in ("copy", "repair", "rejoin"):
                        self.assertGreater(sum(row[3] for row in events), 0)

    def test_drift_is_detected(self):
        with self.assertRaises(AssertionError):
            replay([[2, 1, 2, 0, [2, 4], [2, 3, 3]]], [1, 2, 4], set(), 3)


if __name__ == "__main__":
    unittest.main()
