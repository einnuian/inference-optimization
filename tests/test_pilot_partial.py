"""Check balanced pilot extraction and the first-pass restriction."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
    def test_reverse_only(self):
        rows = list(generate(41))
        report = s.repeat_sensitivity(encoded(rows[:-2]))
        self.assertEqual(len(report), 22)
        self.assertTrue(all(x["exact"] == x["prompts"] == 10 for x in report))
        self.assertTrue(all(x["first"] == x["second"] for x in report))
        with self.assertRaises(ValueError):
            s.repeat_sensitivity(encoded(rows[:39*22]))
        rows[30*22]["prompt"] = "wrong"
        with self.assertRaises(ValueError):
            s.repeat_sensitivity(encoded(rows))

    def test_bind_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cwd, ck = root/"source"/s.RELEASE, root/"compact"
            run = root/"runs"/s.RELEASE/f"L40-{s.JOB}-0"
            code = cwd/"training"/"reuse"
            code.mkdir(parents=True)
            ck.mkdir()
            for name in s.SOURCE:
                (code/name).write_text("test")
            for name in ("trained.json", "selected.pt"):
                (ck/name).touch()
            line = (f"{s.JOB}~{cwd}~sbatch --constraint=A6000|l40|l40s training/reuse/controlled.sbatch "
                    f"auto --joint --mtp --include-local --compact {ck} --count 30 --cap 128 --repeats 2"
                    "~2098-12-16T08:14:14~2098-12-16T09:12:14~TIMEOUT")
            with mock.patch.object(s, "SOURCE", {k: s.sha_file(code/k) for k in s.SOURCE}):
                self.assertEqual(s.launch(line, run, ck)["state"], "TIMEOUT")
                for bad in (line.replace("TIMEOUT", "RUNNING"), line.replace("2098", "2000"),
                            line.replace(str(ck), str(ck)+"-other"), line.replace("128 ", "64 ")):
                    with self.assertRaises(ValueError):
                        s.launch(bad, run, ck)
                (code/"controlled.py").write_text("different")
                with self.assertRaises(ValueError):
                    s.launch(line, run, ck)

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
