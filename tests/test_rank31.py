"""Check the 31-position temperature study against explicit probability tables."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from test_temperature import Target, Toy, bridge
from training.reuse import rank31 as r
from training.reuse.artifacts import digest
from training.reuse.native_panel import make_record
from training.reuse.verified_arms import grid_checks, names
from training.reuse.verified_panel import plan, prompt_order
from training.reuse.verified_score import controlled_checks, validate_row


class Ranks(TestCase):
    def test_factorial(self):
        x = torch.randn(3, 31, 16, 16)
        self.assertEqual({(a, b) for depth, a, b in r.SCALES.values() if depth == 31},
                         {(1, 1), (2, 1), (1, 2), (2, 2)})
        full = r.reference_scores(r.FULL, x)
        half = r.reference_scores(r.FULL.replace("-flex", "-t20-flex"), x)
        for key in r.SCALES:
            out = r.reference_scores(key, x)
            self.assertEqual(out.shape[1], r.SCALES[key][0])
            early = key == r.EARLY or "-t20-" in key
            late = key == r.LATE or "-t20-" in key
            self.assertTrue(torch.equal(out[:, :15], (half if early else full)[:, :15]))
            if out.shape[1] == 31:
                self.assertTrue(torch.equal(out[:, 15:], (half if late else full)[:, 15:]))
        with self.assertRaises(ValueError):
            r.reference_scores(r.LATE, x[:, :15])

    @torch.inference_mode()
    def test_whole_proposals(self):
        torch.manual_seed(43)
        t = Target(Toy().eval())
        drafts = r.drafts((t.model, bridge(t.model)), t, capture=False)
        self.assertEqual(list(drafts), list(r.POLICIES))
        warm = [(j, torch.randint(0, 40, (1, n))) for j, n in enumerate((22, 48))]
        results = grid_checks(drafts, t, warm, ranking=True)
        self.assertEqual(results, [[j, k, 31, d] for j in (0, 1) for k, d in r.STUDY.items()])
        self.assertEqual(drafts[r.EARLY].refiner.slot_scale.flatten().tolist(), [.5]*15+[1.]*16)
        self.assertEqual(drafts[r.LATE].refiner.slot_scale.flatten().tolist(), [1.]*15+[.5]*16)
        drafts[r.LATE].refiner.divisor = 2.
        with self.assertRaises(ValueError):
            grid_checks(drafts, t, warm, ranking=True)

    def test_inputs_and_output_checks(self):
        args = SimpleNamespace(root=None, study=None)
        fake = dict(inputs=[[10]*315]*24, warm=[[10]*72]*2, cap=128, paths={"dspine": "test", "target": "q"},
                    count=24, labels=list(map(str, range(24))), eos=[11])
        with patch("training.reuse.verified_panel.requests", return_value=fake):
            d = plan(args, "rank31", 24)
            with self.assertRaises(ValueError):
                plan(args, "rank31", 30)
        self.assertEqual(d["paths"]["dspine"], "test")
        arms = names("rank31")
        self.assertEqual(len(set(arms)), 11)
        self.assertEqual(d["arms"], arms)
        self.assertEqual((d["capacity"], d["cap"]), (2432, 2048))
        a, b = [list(prompt_order(d, rep)) for rep in (0, 1)]
        self.assertEqual([(i, k) for i, _, k in a], [(i, k) for i, _, k in reversed(b)])
        for name in arms[1:]:
            at = name.split("/")[1]
            short = at == "graph-15" or "first15" in at
            row = make_record(name, 0, 0, 0, .25, [3]*16+[11], d, rounds=1, accepted=16,
                              trace="0"*64, rounds_past15=1, accepted_past15=1)
            if short:
                with self.assertRaises(ValueError):
                    validate_row(row, d, 0, 0, 0, name)
            else:
                validate_row(row, d, 0, 0, 0, name)
        identity = dict(method="controlled", target="q", requests=digest(d), memory=40, timing_peak_bytes=20)
        checks = dict(grids=[[j, k, 31, n] for j in (0, 1) for k, n in r.STUDY.items()],
                      warm={j: {k: dict(ids="ok") for k in arms} for j in ("0", "1")},
                      attention=[dict(start=i, tree=t, exact=32, loss=0.)
                                 for i in (1, 48, 58, 63, 64, 65, 128, 253, 999, 2400)
                                 for t in (False, True)])
        controlled_checks(d, identity, checks)
        checks["grids"].pop()
        with self.assertRaises(ValueError):
            controlled_checks(d, identity, checks)
