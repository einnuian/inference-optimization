"""Test aggregation of the original Compact labels and catches for training drift."""
from unittest import TestCase

from training.reuse import update_inputs as src


class Updates(TestCase):
    def test_control(self):
        from unittest.mock import patch
        audit = dict(turns=36_864)
        data = dict(groups=[[10, 9, 7, 30]]*72, audit=audit, tokens=[720, 648, 504, 2160])
        sig = src.digest(data)
        ref = dict(data=data, release=src.PREPARATION)
        with patch.object(src, "read", return_value=ref), patch.object(src, "EXPOSURE", sig):
            self.assertEqual(src.control("test", audit), (sig, data["groups"]))
            with self.assertRaises(ValueError):
                src.control("test", {})
            ref["data"]["groups"][0] = [11, 9, 7, 30]
            with self.assertRaises(ValueError):
                src.control("test", audit)

    def test_positions(self):
        self.assertEqual(src.supported(3, [0, 1, 2]), (3, 2, 6))
        self.assertEqual(src.supported(12, [0, 3, 6]), (3, 3, 20))
        for bad in ([1, 1], [-1], [4]):
            with self.assertRaises(ValueError):
                src.supported(4, bad)

    def test_batches(self):
        order = [0, 1]*512
        rows, a = src.schedule([(4, 2), (106, 95)], order)
        self.assertEqual(a, src.schedule([(4, 2), (106, 95)], order)[1])
        self.assertNotEqual(a, src.schedule([(4, 2), (106, 95)], order[::-1])[1])
        for k, big in enumerate(src.batches(rows, 512)):
            small = src.batches(rows, 8)[64*k:64*(k+1)]
            self.assertEqual(big, tuple(map(sum, zip(*small))))
        with self.assertRaises(ValueError):
            src.batches(rows[1:], 512)

    def test_learning_rate(self):
        ref = (1500, 544, 400, 951)
        entry = dict(step=1, turns=512, tokens=1500, lr=.0004, seconds=1., norm=5.,
                     train=dict(first=[0, 544], second=[0, 400], supervised=951,
                                loss=4., kl=3., weight=1.))
        src.verify_record(entry, 1, 512, ref)
        for bad in (dict(tokens=1501), dict(turns=8), dict(lr=.0003), dict(norm=float("inf"))):
            with self.assertRaises(ValueError):
                src.verify_record(entry | bad, 1, 512, ref)
