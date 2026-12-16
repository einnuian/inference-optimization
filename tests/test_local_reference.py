"""Exercise both the seven-position native path and common-prefix probes."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.local_reference import Reference, compare
from training.reuse.matched_calls import trace


def extract(states, layers):
    return states[layers[0]+1]


class API:
    def _init_context(self, initial_output):
        seq = NS(n=0)
        seq.get_seq_length = lambda: seq.n
        return NS(past_key_values_draft=seq, target_hidden_states=initial_output.hidden_states[1])

    def _update(self, context, verified):
        n = verified.accepted_draft_tokens+1
        context.target_hidden_states = verified.target_output.hidden_states[1][:, :n]

    def _propose(self, context, output_ids, position_ids, start):
        context.past_key_values_draft.n = start
        if int(context.target_hidden_states[0, -1, 0]) != int(output_ids[0, start-1]):
            raise ValueError("Wrong previous token")
        return NS(verify_input_ids=output_ids[:, -1:]+torch.arange(8)[None], draft_token_count=7)


class Native(unittest.TestCase):
    def setUp(self):
        self.draft = Reference(NS(target_layer_ids=[0]), API, extract)
        self.h = {1: torch.arange(45)[None, :, None]}
        self.x, self.y = list(range(5)), list(range(5, 46))

    def test_cache_and_common_prefixes(self):
        for fixed, count in [(True, 3), (False, 5)]:
            rows = trace(self.draft, self.h, self.x, self.y, fixed=fixed)
            self.assertEqual(compare(rows, rows, self.y, fixed)["common"], count)
            b = deepcopy(rows)
            b[0]["guesses"][-1] += 1
            b[0]["hits"] -= 1
            b[0]["advance"] -= 1
            if fixed:
                result = compare(rows, b, self.y, fixed)
                self.assertEqual(result["different_tokens"], 1)
                self.assertEqual(result["different_hits"], 1)
                self.assertEqual(result["different_first"], 0)
            else:
                with self.assertRaises(ValueError):
                    compare(rows, b, self.y, fixed)

    def test_invalid_length_or_history(self):
        bad = {1: self.h[1].clone()}
        bad[1][0, 4] = -1
        with self.assertRaises(ValueError):
            trace(self.draft, bad, self.x, self.y, fixed=False)
        with self.assertRaises(ValueError):
            self.draft.collect(None, 10)
