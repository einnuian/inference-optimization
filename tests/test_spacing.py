"""Compare training coverage with identical assistant positions at the end of each reply."""
import unittest
from types import SimpleNamespace

from training.refresh_warmup import sample_cuts
from training.reuse.spacing import spread, verify_exposure
from training.reuse.train import validate_recipe


class SpacingTest(unittest.TestCase):
    def test_count_per_slot_and_bounds(self):
        for n in (1, 2, 6, 7, 8, 61, 64, 65, 66, 70, 80, 448, 511, 512, 849, 4096):
            for rank in (0, 82, 2047, 18431):
                ref = sample_cuts(n, 64, 42, rank)
                grid = spread(n, 42, rank)
                self.assertEqual(grid, spread(n, 42, rank))
                self.assertEqual(len(grid), len(set(grid)))
                self.assertTrue(0 <= min(grid) <= max(grid) < n)
                self.assertEqual([min(n-i,7) for i in ref], [min(n-i,7) for i in grid])
                if n <= 64:
                    self.assertEqual(grid, ref)
                else:
                    full = sorted(i for i in grid if i < n-6)
                    gaps = [b-a for a,b in zip(full, full[1:]+[full[0]+n-6])]
                    self.assertLessEqual(max(gaps)-min(gaps), 1)
        with self.assertRaises(ValueError):
            spread(0, 42, 0)

    def test_coverage_on_long_answers(self):
        grid = spread(1024, 42, 0)
        self.assertEqual(len({i+j for i in grid for j in range(7)}), 448)
        self.assertNotEqual(grid, spread(1024, 42, 1))

    def test_registration_and_counts(self):
        opts = dict(mode="prefix", gpu="cpu", sampler="spread", features="panel", limit=256,
                    chunk=64, anchors=64, turns_per_update=8)
        validate_recipe(SimpleNamespace(**opts))
        validate_recipe(SimpleNamespace(**dict(opts, gpu="L40", limit=2304)))
        for k, v in dict(anchors=512, limit=2304, mode="overlap", revisit="fixed", gpu="L40S",
                         capacity_replay="x", dspark_recipe=True, pause_after=0, features=None,
                         turns_per_update=64, chunk=32).items():
            with self.assertRaises(ValueError, msg=k):
                validate_recipe(SimpleNamespace(**dict(opts, **{k:v})))
        for step, starts, labels, tokens in ((256,129260,897637,3235040),(2304,1167256,8105875,28875903)):
            state = dict(step=step, validated=step, anchors=starts, rows=labels, tokens=tokens)
            verify_exposure(state)
            for k in state:
                with self.assertRaises(ValueError):
                    verify_exposure(dict(state, **{k:state[k]-1}))
