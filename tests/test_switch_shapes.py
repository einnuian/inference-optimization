"""Cover each width, owner, and active subset on a small CPU model."""
from unittest import TestCase

from test_paired_qwen import TinyQwen
from training.reuse.packet_layout import SWITCH_LAYOUTS, shapes
from training.reuse.packet_checks import MULTI, prefixes, validate
from training.reuse.paired_qwen import PairedQwen
from training.reuse.width_switch import WIDTHS, options


class TestShapes(TestCase):
    def test_shapes(self):
        engine = PairedQwen(TinyQwen().eval(), 192, fixed=False, owners=4, row_limit=128)
        self.assertEqual(tuple(n for n,t in SWITCH_LAYOUTS if t), WIDTHS)
        keys = [engine.key(group, 4, 128) for n,t in SWITCH_LAYOUTS
                for group in shapes(engine, n, t, switching=True)]
        self.assertEqual(len(keys), 95)
        self.assertEqual(len(set(keys)), 95)
        for key in keys:
            self.assertLessEqual(sum(k for _, k, _ in key), 128)
            self.assertEqual(tuple(sorted(key)), key)
            if key[0][2]:
                self.assertIn(key[0][1], options(len(key)))
        with self.assertRaises(ValueError):
            list(shapes(engine, 24, True, switching=True))

    def test_receipt(self):
        lengths = prefixes(SWITCH_LAYOUTS)
        self.assertEqual(lengths[-1], 2432)
        rows = [dict(width=n, routed=t, owners=list(g), owner=i, prefix=lengths[i],
                     first_changed_state=None, identical_decisions=n, identical_cache=True, identical_logits=True)
                for n,t in SWITCH_LAYOUTS for g in MULTI if n*len(g) <= 128 for i in g]
        self.assertEqual(len(rows), 164)
        validate(rows, SWITCH_LAYOUTS)
        with self.assertRaises(ValueError):
            validate(rows[:-1], SWITCH_LAYOUTS)
        rows[-1]["identical_cache"] = False
        with self.assertRaises(ArithmeticError):
            validate(rows, SWITCH_LAYOUTS)
