"""Check readout replay ordering, timing units and captured tensor isolation on CPU."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import torch

from training.reuse import readout_replay as replay
from training.reuse.readout_graph import project, shortlist


class TestReadoutReplay(TestCase):
    def test_mirrored_samples_and_verified_aggregation(self):
        keys = [(c, a) for c in ("projection", "shortlist", "combined") for a in ("full", "reduced")]
        values = [float(i) for i in range(1, 49)]
        values[4] += 80.
        receipt = replay._receipt(values)
        replay.validate(json.loads(json.dumps(receipt)))
        self.assertEqual([(s["component"], s["arm"]) for s in receipt["samples"]],
                         (keys + keys[::-1]) * 4)
        self.assertEqual(receipt["mean_us"]["combined"]["full"], 34.5)
        self.assertEqual(receipt["mean_us"]["combined"]["reduced"], 24.5)
        for value in (0., -1., float("inf"), float("nan"), True, None):
            changed = [dict(s) for s in receipt["samples"]]
            changed[0]["us"] = value
            with self.assertRaises(ValueError):
                replay.validate(dict(receipt, samples=changed))
        for patch in (dict(samples=receipt["samples"][:-1]), dict(matched=False),
                      dict(samples=receipt["samples"][1:] + receipt["samples"][:1]),
                      dict(mean_us={}), dict(inner=True), dict(samples=[{}])):
            with self.assertRaises(ValueError):
                replay.validate(dict(receipt, **patch))

    def test_replay_must_refresh_scores_and_ids(self):
        graph = Mock()
        scores, ids = torch.ones(31, 20), torch.arange(16).expand(31, 16)
        outputs = [(scores.clone(), scores), (ids.clone(), ids)]
        with self.assertRaises(ArithmeticError):
            replay._fresh(graph, outputs)
        graph.replay.side_effect = lambda: [x.copy_(y) for x, y in outputs]
        replay._fresh(graph, outputs)
        with self.assertRaises(ArithmeticError):
            replay._fresh(graph, [(scores, scores)])
        self.assertTrue(torch.all(scores == 1))

    def test_clock_excludes_warmup_and_normalizes_per_owner(self):
        clock = Mock()
        clock.start.elapsed_time.return_value = 3.2
        self.assertEqual(replay._time(clock.graph, clock.start, clock.end), 100.)
        self.assertEqual([c[0] for c in clock.mock_calls],
                         ["graph.replay", "start.record"] + ["graph.replay"] * 8
                         + ["end.record", "end.synchronize", "start.elapsed_time"])

    @torch.inference_mode()
    def test_shared_hidden_and_private_graph_outputs(self):
        weight = torch.arange(96.).view(24, 4)
        ids = torch.arange(19, -1, -1)
        pack = SimpleNamespace(ids=ids, project=lambda x: x @ weight[ids].T)
        hidden = [torch.full((31, 4), float(i)) for i in range(4)]
        for projection in (None, pack):
            drafts = []
            for x in hidden:
                d = SimpleNamespace(head=lambda h: h @ weight.T, pack=projection, last_hidden=x.clone())
                d.last_scores = project(d, d.last_hidden)
                d.last_candidates = shortlist(d, d.last_scores)
                drafts.append(d)
            saved = [(d.last_hidden, d.last_scores, d.last_candidates) for d in drafts]
            for component in replay.COMPONENTS:
                outputs = replay._outputs(component, drafts, hidden)
                self.assertEqual(len(outputs), 8 if component == "combined" else 4)
                replay._check(outputs)
                for actual, expected in outputs:
                    self.assertNotEqual(actual.data_ptr(), expected.data_ptr())
                    actual[0, 0] += 1
                    with self.assertRaises(ArithmeticError):
                        replay._check([(actual, expected)])
            for d, (x, scores, candidates) in zip(drafts, saved, strict=True):
                self.assertIs(d.last_hidden, x)
                self.assertIs(d.last_scores, scores)
                self.assertIs(d.last_candidates, candidates)
                self.assertTrue(torch.equal(scores, project(d, x)))
                self.assertTrue(torch.equal(candidates, shortlist(d, scores)))
            with self.assertRaises(ArithmeticError):
                replay._check(replay._outputs("combined", drafts, hidden[::-1]))
        with self.assertRaises(ValueError):
            replay.probe([], [])
