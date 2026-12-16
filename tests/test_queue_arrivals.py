"""Use unbalanced groups to test reconstruction of a single simultaneous burst."""
from copy import deepcopy
from unittest import TestCase

from test_queue_results import records, POLICIES
from training.reuse.queue_arrivals import analyze, timeline
from training.reuse.queue_plan import EVALUATION, QUARTETS


class TestArrivals(TestCase):
    def test_clock_offsets_do_not_change_service(self):
        _,rows,_ = records()
        a = analyze(rows)
        self.assertEqual(len(a),2*len(POLICIES))
        for rec in a:
            per = 1 if rec["method"]=="profiled" else 2
            self.assertEqual(rec["grouped_seconds"],24*per)
            self.assertEqual(rec["refill_seconds"],24*per)
            self.assertAlmostEqual(rec["separate_arrivals"]["first"]["mean"],1.7)
            self.assertAlmostEqual(rec["common_grouped"]["first"]["mean"],1.7+10*per)
            self.assertAlmostEqual(rec["common_refill"]["first"]["mean"],11.7)
            self.assertAlmostEqual(rec["paired"]["ready"]["mean_seconds_saved"],10*(per-1))
            self.assertAlmostEqual(rec["common_grouped"]["ready"]["p95"],20*per+2.3)

    def test_idle_tail_and_reverse_benchmark_order(self):
        _,rows,_ = records()
        for r in rows:
            if len(r["indices"])==4:
                r["seconds"] += 10*QUARTETS.index(r["indices"])
        for a,b in zip(*[[r for r in analyze(rows) if r["repeat"]==j] for j in (0,1)],strict=True):
            self.assertEqual(a["method"],b["method"])
            self.assertEqual(a["common_grouped"],b["common_grouped"])
            self.assertEqual(a["service_seconds_saved"],150)
        parts = [r for r in rows if r["method"]=="profiled" and r["repeat"]==0 and len(r["ids"])==4]
        clock = timeline(parts,True)
        self.assertAlmostEqual(clock[EVALUATION[8]]["ready"],18.3)
        self.assertAlmostEqual(clock[EVALUATION[-1]]["ready"],123.3)
        with self.assertRaises(ValueError):
            timeline(parts[::-1],True)

    def test_bad_clock_or_input(self):
        _,rows,_ = records()
        for edit in ("drop","methods","clock","tokens"):
            invalid = deepcopy(rows)
            if edit=="drop":
                invalid.pop()
            elif edit=="methods":
                invalid[2]["method"] = "wrong"
            elif edit=="clock":
                invalid[-1]["first"][0] = float("nan")
            else:
                invalid[1]["ids"][0] = [56]
            with self.assertRaises(ValueError):
                analyze(invalid)
