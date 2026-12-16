"""Check that local chains consume exactly the confirmed prefix and their own schedules."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from test_compact_graph import FakeTarget
from test_graphdraft import Toy
from training.reuse.compact import Compact, Config
from training.reuse.compact_graph import CapturedCompact
from training.reuse.graphdraft import GraphDraft
from training.reuse.matched_calls import audit, trace


class Known:
    def begin(self, tokens, output, positions, prefix_size):
        self.cursor = prefix_size
        self.previous = tokens[0, :prefix_size].tolist()

    def collect(self, output, n):
        self.cursor += n
        self.previous += [int(x) for x in output.hidden_states[1][0, :, 0]]
        if n != len(output.hidden_states[1][0]):
            raise ValueError("Extra rows")

    def propose(self, tokens, start):
        assert tokens.shape == (1, self.cursor+1)
        assert start == self.cursor
        assert self.previous == tokens[0, :start].tolist()
        return SimpleNamespace(ids=tokens[:, -1:]+torch.arange(1, 8)[None]), False


class Chains(unittest.TestCase):
    def test_full_partial_and_mismatched_steps(self):
        prompt = list(range(4))
        answer = list(range(4, 41))
        h = {1: torch.arange(40).view(1, 40, 1)}
        for fixed in [False, True]:
            data = trace(Known(), h, prompt, answer, fixed=fixed)
            totals = audit(data, answer, fixed=fixed)
            self.assertEqual(totals["rounds"], 3 if fixed else 5)
            self.assertEqual(totals["matched7"], 2 if fixed else 4)
            self.assertEqual(totals["eligible7"], totals["matched7"])
            with self.assertRaises(ValueError):
                audit(data[:-1], answer, fixed=fixed)
            bad = deepcopy(data)
            bad[0]["guesses"][1] += 1
            with self.assertRaises(ValueError):
                audit(bad, answer, fixed=fixed)
        answer[0] = 90
        h[1][0, 4, 0] = 90
        data = trace(Known(), h, prompt, answer, fixed=False)
        self.assertEqual(data[0]["advance"], 1)
        self.assertEqual(data[1]["advance"], 8)
        self.assertEqual(audit(data, answer, fixed=False)["advance"], len(answer)-1)

    @torch.inference_mode()
    def test_both_runtime_families_reset_between_policies(self):
        torch.manual_seed(12)
        target = FakeTarget()
        c = Config(target=16, vocab=79, taps=(0, 2), window=32, slots=7,
                   width=16, ffn=32, heads=2, layers=1, rank=8)
        m = Compact(c).eval()
        q, a = list(range(19)), list(range(40))
        h = {k: torch.randn(1, 58, 16) for k in (1, 3)}
        for draft in (CapturedCompact(m, target, "graph-7"),
                      GraphDraft(Toy().eval(), "dflash-deepspec", "graph-7", target, capacity=96)):
            natural = trace(draft, h, q, a, fixed=False)
            probes = trace(draft, h, q, a, fixed=True)
            self.assertEqual(natural[0], probes[0])
            self.assertEqual(audit(probes, a, fixed=True)["rounds"], 3)
            changed = {k: x.clone() for k, x in h.items()}
            for x in changed.values():
                x[:, len(q):] = 0.
            altered = trace(draft, changed, q, a, fixed=True)
            self.assertEqual(probes[0], altered[0])
