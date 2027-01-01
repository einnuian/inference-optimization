"""Exercise full cutoff ties and the paired qualification on CPU."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from test_temperature import Target, Toy, bridge
from training.reuse import readout_checks as checks
from training.reuse.packed_head import PackedHead
from training.reuse.packet_system import DEEP
from training.reuse.readout_graph import ReadoutGraph


class TestReadoutChecks(TestCase):
    @patch.object(checks, "VOCAB", 24)
    def test_full_allows_cutoff_ties_only(self):
        scores = torch.zeros(31, 24)
        scores[:, 0] = 1
        scores[:, 23] = -1
        chosen = torch.arange(16, dtype=torch.int32).repeat(31, 1)
        chosen[0, 15] = 19
        self.assertEqual(checks._shortlist(scores, chosen.flip(-1)), 1)
        for index, token in ((0, 16), (0, 1), (15, 23), (1, 24), (1, -1)):
            invalid = chosen.clone()
            invalid[0, index] = token
            with self.assertRaises(ValueError):
                checks._shortlist(scores, invalid)
        for invalid in (chosen.float(), chosen[:-1], chosen[:, :-1]):
            with self.assertRaises(ValueError):
                checks._shortlist(scores, invalid)
        scores[0, 21] = -torch.inf
        with self.assertRaises(ValueError):
            checks._shortlist(scores, chosen)

    @patch.object(checks, "ROWS", 24)
    def test_packed_uses_smallest_global_ids(self):
        ids = 2*torch.arange(24).flip(0)
        scores = torch.zeros(31, 24)
        chosen = (2*torch.arange(16)).repeat(31, 1)
        self.assertEqual(checks._shortlist(scores, chosen, ids), 0)
        for token in (31, 32, 28):
            chosen[0, -1] = token
            with self.assertRaises(ValueError):
                checks._shortlist(scores, chosen, ids)

    @torch.inference_mode()
    @patch.multiple(checks, VOCAB=41, ROWS=24)
    def test_four_replays_and_guards(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(271)
        model = Toy().eval().requires_grad_(False)
        net, parts = Target(model), (model, bridge(model))
        net.all_pos = torch.arange(2496)
        engine = SimpleNamespace(target=net, banks=[net]*4)
        warm = [torch.randint(40, (1, 5)) for _ in range(4)]
        order = torch.randperm(41)
        pack = PackedHead(model.head.weight, order, 24, "fixed", reserve=8, context=4)

        def graph(projection):
            draft = ReadoutGraph(parts, "dspine", DEEP, net, 2496)
            draft.pack = projection
            # Bind the toy CPU calculation once and detect any later direct forward.
            compute = draft.forward
            draft.graph = SimpleNamespace(replay=lambda: setattr(draft, "output", compute()))
            draft.forward = Mock(side_effect=AssertionError("Called a captured drafter directly"))
            return draft

        full, reduced = [graph(None) for _ in warm], [graph(pack) for _ in warm]
        args = engine, full, reduced, warm
        with patch.object(checks, "ORDER_SHA", checks.digest(order.tolist())):
            rows = checks.qualify(*args, order)
            checks.validate(json.loads(json.dumps(rows)))
            self.assertEqual([d.cursor for d in full], list(checks.LENGTHS))
            self.assertEqual([d.cursor for d in reduced], list(checks.LENGTHS))
            for invalid in (order.float(), order.flip(0)):
                with self.assertRaises(ValueError):
                    checks.qualify(*args, invalid)
            with patch.object(pack, "ids", pack.ids.float()), self.assertRaises(ValueError):
                checks.qualify(*args, order)
            with patch.object(full[0], "graph", None), self.assertRaises(ValueError):
                checks.qualify(*args, order)
            with self.assertRaises(ValueError):
                checks.qualify(engine, [full[0]]*4, reduced, warm, order)
            for d in (full[0], reduced[0]):
                replay = d.graph.replay
                for field in ("last_hidden", "last_scores", "last_candidates", "output", "grid", "values"):
                    def corrupt():
                        replay()
                        grid, values = d.refiner.last_grid
                        if field == "grid":
                            d.refiner.last_grid = grid[:, :-1], values
                        elif field == "values":
                            values.fill_(float("nan"))
                        else:
                            setattr(d, field, getattr(d, field)+1)
                    with patch.object(d.graph, "replay", corrupt), self.assertRaises(ValueError):
                        checks.qualify(*args, order)
            # A matched pair of stale graphs can agree with each other.
            with patch.object(full[0].graph, "replay", lambda: None), \
                    patch.object(reduced[0].graph, "replay", lambda: None), \
                    self.assertRaisesRegex(ArithmeticError, "cache write"):
                checks.qualify(engine, full, reduced, warm[::-1], order)
            pack.packed[0, 0] += 1
            with self.assertRaises(ValueError):
                checks.qualify(*args, order)

    def test_receipts(self):
        rows = [dict(owner=i, prefix=n, full_tie_sets=2, different=1, max_error=0.01,
                     rounding_changed_sets=1, changed_sets_vs_full=3, reordered_sets=2,
                     same_full_tree=False) for i, n in enumerate(checks.LENGTHS)]
        checks.validate(rows)
        for invalid in (rows[:-1], rows[::-1], [None]*4):
            with self.assertRaises(ValueError):
                checks.validate(invalid)
        for key, value in (("owner", False), ("prefix", 62), ("full_tie_sets", 32),
                           ("different", 0), ("max_error", float("nan")), ("max_error", -1.),
                           ("rounding_changed_sets", 2), ("changed_sets_vs_full", 32),
                           ("reordered_sets", 29), ("same_full_tree", 1)):
            with self.assertRaises(ValueError, msg=key):
                checks.validate([dict(rows[0], **{key: value}), *rows[1:]])
