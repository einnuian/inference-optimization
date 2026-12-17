import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from training.reuse.controlled import check_widths, require_ordered_verifier
from training.reuse.decode import Block, generate
from training.reuse.pilot import replay
from training.reuse.schedule import admit, trim
from training.reuse.summarize import check
from training.reuse.wide import WideDraft


class Schedule(unittest.TestCase):
    def test_verifier_coverage(self):
        for name in ("lengths", "wide"):
            a = NS(lengths=name == "lengths", wide=name == "wide")
            require_ordered_verifier(a)
            self.assertTrue(a.ordered and a.check_order and a.uniform_norm and a.uniform_silu)
        rows = [dict(rows=16, widths=[dict(width=n, identical=True, matches=16) for n in range(2, 17)])]
        check_widths(rows, range(1, 17))
        with self.assertRaises(ValueError):
            check_widths(rows, range(1, 10))
        with self.assertRaises(ValueError):
            check_widths([], range(1, 17))
        rows[0]["widths"][9]["identical"] = False
        with self.assertRaises(ValueError):
            check_widths(rows, range(1, 17))

    def test_first_fall_and_survival(self):
        self.assertEqual(admit([.5, .5, 1.], [1, 1.2, 1.5, .7]), 1)
        self.assertEqual(admit([.5, 1.], [1, 1.5, .5]), 0)
        self.assertEqual(admit([.99]*7, [1.]*8), 7)
        with self.assertRaises(ValueError):
            admit([.1], [0., 1.])
        with self.assertRaises(ValueError):
            admit([.1], [1.])
        with self.assertRaises(ValueError):
            WideDraft(NS(markov_head=True), "open-7-schedule")

    def test_trim_uses_proposed_predecessors(self):
        guesses = torch.tensor([[6, 8, 4]])
        def conf(m, proposal_hidden_states, draft_input_ids, sampled_tokens, block_size):
            self.assertIs(guesses, sampled_tokens)
            self.assertEqual(block_size, 3)
            return torch.tensor([[2., -2., 4.]])
        ops = NS(_predict_confidence_logits=conf, _confident_prefix_length=lambda *a, **k: 1)
        with patch.dict(sys.modules, {"deepspec.eval.dspark.draft_ops": ops}):
            for mode in ("half", "schedule"):
                result = trim(None, None, None, guesses, mode, [1., 1., 2., 2.])
                self.assertEqual(result.tolist(), [[6]])

    def test_zero_draft_replay_and_eos(self):
        from training.reuse.static import Cursor
        def model(input_ids, past_key_values, **kw):
            past_key_values.size += input_ids.size(1)
            return NS(logits=torch.nn.functional.one_hot(input_ids+1, 9).float())
        draft = NS(allow_empty=True, begin=lambda *a: None, update=lambda *a: None,
                   propose=lambda x, start: (Block(x[:, :0], None), False))
        with patch.dict(sys.modules, {"transformers": NS(DynamicCache=Cursor)}):
            args = (model, torch.tensor([[0, 1]]), draft, 6, {5})
            ids, events = generate(*args, audit=True)
            self.assertEqual(ids, [2, 3, 4, 5])
            replay(events, ids, {5}, 6)
            row = dict(key="dspark", policy="open-7-schedule", count=4, ids=ids, seconds=.1,
                       rounds=3, accepted=0, reused=0, events=[e[:4] for e in events])
            check(row, 6)
            row["policy"] = "fresh"
            with self.assertRaises(ValueError):
                check(row, 6)
            draft.allow_empty = False
            with self.assertRaises(ValueError):
                generate(*args)
