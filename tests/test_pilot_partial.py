"""Check balanced pilot extraction and the first-pass restriction."""
import json
import unittest

from training.reuse import pilot_partial as s


def generate(n):
    labels = s.panel_order()
    keys = [(a, b) for a, rules in s.methods() for b in rules]
    for z in range(n):
        rep, i = divmod(z, 30)
        label = labels[29-i if rep else i]
        for j, (k, p) in enumerate(s.order_for(keys, label, rep)):
            target = k == "target"
            events = [] if target else [[15 if "15" in p else 7, 0, 1, 0]]
            yield dict(key=k, policy=p, repeat=rep, prompt=label, prompt_tokens=18, order=j,
                       seconds=2. if target else 1., ids=[7, 151645], count=2, events=events,
                       rounds=1, accepted=0, reused=0)


def encoded(rows):
    return b"".join(json.dumps(r).encode()+b"\n" for r in rows)


class Screen(unittest.TestCase):
    def test_complete_only(self):
        for count in (10, 12, 23, 30, 33):
            raw = encoded(generate(count))+b"{"
            subset, audit = s.parse(raw, s.panel_order())
            self.assertEqual(audit["balanced"], min(30, 10*(count//10)))
            self.assertTrue(audit["partial_line"])
            totals, ratios = s.report(subset)
            self.assertEqual(len(totals), 22)
            self.assertEqual(audit["used"], audit["balanced"]*22)
            self.assertEqual(ratios[0]["saved_pct"], 50.)
            self.assertEqual(ratios[0]["low"], "" if count < 20 else 50.)

    def test_wrong_order(self):
        rows = list(generate(11))
        for x in (rows[:-25], rows[1:], rows[:2]+rows[1:]):
            with self.assertRaises(ValueError):
                s.parse(encoded(x), s.panel_order())

    def test_different_output(self):
        rows = list(generate(10))
        changed = next(x for x in rows if x["key"]+"/"+x["policy"] == s.CHAIN)
        changed["ids"][0] += 1
        subset, _ = s.parse(encoded(rows), s.panel_order())
        totals, effects = s.report(subset)
        self.assertEqual(next(q["exact"] for q in totals if q["method"] == s.CHAIN), 9)
        self.assertFalse(any(s.CHAIN in (r["base"], r["method"]) for r in effects))
