import unittest

from training.reuse.continue_control import prepare


class UpdateLimit(unittest.TestCase):
    def test_schedule_and_state(self):
        settings = {"sampler": "a", "steps": 2304}
        progress = {"step": 256, "validated": 256, "best": {"step": 128}}
        old = dict(settings, limit=256)
        meta = dict(signature=old, progress=progress)
        ck = dict(meta, optimizer={"state": {1: 2}}, rng=3, cuda_rng=4)
        best = dict(signature=old, best=progress["best"])
        x, y = prepare(ck, best, meta, settings)
        self.assertEqual(x["signature"], dict(settings, limit=2304))
        self.assertEqual(x["signature"], y["signature"])
        self.assertEqual(ck["signature"]["limit"], 256)
        self.assertIs(x["optimizer"], ck["optimizer"])
        self.assertEqual(x["rng"], ck["rng"])
        self.assertRaises(ValueError, prepare, ck, best, meta, dict(settings, sampler="b"))
        self.assertRaises(ValueError, prepare, dict(ck, optimizer={"state": {}}), best, meta, settings)
        self.assertRaises(ValueError, prepare, ck, dict(best, best=None), meta, settings)
