"""Check queue timing, paired grades and native equality on small synthetic traces."""
from unittest import TestCase

from training.reuse.artifacts import digest
from training.reuse.golem_joint import NATIVE
from training.reuse.golem_queue_metrics import summarize
from training.reuse.golem_study import BASE, BATCHED, METHODS, SERIAL
from training.reuse.paired import export

TARGET, DRAFT = NATIVE


def grade(i, ids):
    if ids[-1] != 99:
        return "capped"
    return "correct" if ids[0] == i else "wrong"


class QueueMetrics(TestCase):
    def setUp(self):
        self.data = dict(count=24, slots=4, methods=list(METHODS), native=NATIVE, inputs=[[i] for i in range(24)])
        self.rows = {}
        for method, time in zip([*METHODS, *NATIVE], (5., 4., 2., 6., 3.), strict=True):
            for phase in (0, 1):
                order = list(range(24)) if phase == 0 else list(range(23, -1, -1))
                row = dict(method=method, phase=phase, indices=order, seconds=time+phase,
                           inputs=digest([self.data["inputs"][i] for i in order]),
                           ids=[[i, 99] if i != 23 else [99] for i in order])
                if method in NATIVE:
                    row["usage"] = [dict(rounds=1, proposed=15, accepted=1) if method == DRAFT and i != 23
                                    else dict(rounds=0, proposed=0, accepted=0) for i in order]
                else:
                    event = [0, 0, 1, 0] if method == SERIAL else [31, 1, 1, 0]
                    row["steps"] = [[event] if i != 23 else [] for i in order]
                    row["rounds"] = [[k, event[0]+1, .2*j+.1, .2*j+(.15 if k == 4 else .25)]
                                     for j, k in enumerate([4]*5+[3])]
                    # Prompt 23 ends during prefill, so its slot can refill immediately.
                    admissions = [max(0, j-phase)//4 for j in range(24)]
                    row["admitted"] = [[k, .2*k+.01*(j-4*k)] for j, k in enumerate(admissions)]
                    row["first"] = [t+.005 for _, t in row["admitted"]]
                    row["done"] = [.2*k+.12 if i != 23 else t+.005
                                   for i, (k, t) in zip(order, row["admitted"], strict=True)]
                self.rows[method, phase] = row

    def score(self, grader=grade):
        result = summarize(self.data, self.rows.values(), grader)
        self.totals = {(r["method"], r["phase"]): r for r in result["totals"]}
        self.pairs = {(r["before"], r["after"], r["phase"]): r for r in result["comparisons"]}
        return result

    def test_reverse_pairing_and_pooled_cost(self):
        result = self.score()
        self.assertEqual(len(self.totals), 15)
        self.assertEqual(len(self.pairs), 30)
        self.assertTrue(all(r["exact"] for r in self.pairs.values()))
        for records in result.values():
            self.assertEqual(len(export(records).splitlines()), len(records)+1)
        for phase, n, seconds in ((0, 1, 2.), (1, 1, 3.), ("pooled", 2, 5.)):
            row = self.totals[BATCHED, phase]
            self.assertEqual((row["prompts"], row["requests"], row["equal_repeat"]), (24, 24*n, 24*n))
            self.assertEqual((row["correct"], row["tokens"], row["seconds"]), (23*n, 47*n, seconds))
            self.assertEqual(row["tokens_s"], 47*n/seconds)
            self.assertEqual(row["gpu_s_correct"], seconds/(23*n))
            self.assertEqual((row["calls"], row["request_steps"], row["proposed"]), (6*n, 23*n, 713*n))
            self.assertEqual((row["slot_utilization"], row["tail_fraction"]), (23/24, 1/6))
            self.assertEqual((row["accepted_per_step"], row["acceptance_rate"]), (1., 1/31))
            native = self.totals[DRAFT, phase]
            self.assertEqual((native["accepted"], native["acceptance_rate"]), (23*n, 1/15))
            for field in ("calls", "slot_utilization", "tail_fraction"):
                self.assertIsNone(native[field])
        pair = self.pairs[BASE, BATCHED, "pooled"]
        self.assertEqual(pair["elapsed_ratio"], 9/5)
        self.assertAlmostEqual(pair["saved_pct"], 100*4/9)
        self.assertAlmostEqual(pair["correct_cost_saved_pct"], 100*4/9)
        self.assertIsNone(self.totals[SERIAL, 0]["acceptance_rate"])

    def test_common_arrival_clocks_and_round_time(self):
        self.score()
        row = self.totals[BATCHED, "pooled"]
        # Reversing the order admits one extra request in the first round.
        wait = (24*.515+24*.515-5*(.2-.04))/48
        self.assertAlmostEqual(row["mean_wait_s"], wait)
        self.assertAlmostEqual(row["mean_first_s"], wait+.005)
        self.assertAlmostEqual(row["mean_ready_s"], (2*(11+23*.12)+1.035+.005)/48)
        self.assertAlmostEqual(row["p95_ready_s"], 1.12)
        self.assertAlmostEqual(row["slot_time_utilization"], (4*.25+3*.15)/(4*.4))
        self.assertNotEqual(row["slot_time_utilization"], row["slot_utilization"])
        self.assertIsNone(self.totals[TARGET, "pooled"]["request_steps"])
        self.assertEqual(self.totals[DRAFT, "pooled"]["request_steps"], 46)
        for method in NATIVE:
            for field in ("slot_time_utilization", "mean_wait_s", "mean_first_s", "mean_ready_s", "p95_ready_s"):
                self.assertIsNone(self.totals[method, "pooled"][field])

    def test_changed_native_answers(self):
        row = self.rows[DRAFT, 1]
        row["ids"][-1] = [64, 22]
        row["ids"][-2] = [64, 99]
        row["ids"][0] = [23, 99]
        row["usage"][0] = dict(rounds=1, proposed=15, accepted=0)
        self.score()
        changed = self.totals[DRAFT, 1]
        self.assertEqual((changed["correct"], changed["capped"], changed["lost"], changed["gained"]),
                         (22, 1, 2, 1))
        pooled = self.totals[DRAFT, "pooled"]
        self.assertEqual((pooled["mismatch_repeat"], pooled["mismatch_target"], pooled["equal_controlled"]),
                         (6, 3, 45))
        pair = self.pairs[TARGET, DRAFT, "pooled"]
        self.assertEqual(pair["mismatches"], 3)
        self.assertFalse(pair["exact"])
        self.assertAlmostEqual(pair["correct_cost_saved_pct"], 100*(1-(7/45)/(13/46)))
        clean = self.pairs[TARGET, DRAFT, 0]
        self.assertTrue(clean["identical"])
        self.assertFalse(clean["exact_references"])
        self.assertFalse(clean["exact"])
        self.assertTrue(self.pairs[BASE, BATCHED, "pooled"]["exact"])

    def test_shared_native_drift_and_changed_reference(self):
        for phase in (0, 1):
            for method in NATIVE:
                row = self.rows[method, phase]
                row["ids"][row["indices"].index(4)] = [65, 99]
        self.score()
        row = self.totals[DRAFT, "pooled"]
        self.assertEqual((row["equal_target"], row["equal_repeat"], row["lost"], row["lost_controlled"]),
                         (48, 48, 0, 2))
        self.assertTrue(self.pairs[TARGET, DRAFT, "pooled"]["identical"])
        self.assertFalse(self.pairs[TARGET, DRAFT, "pooled"]["exact"])
        for phase in (0, 1):
            row = self.rows[DRAFT, phase]
            row["ids"][row["indices"].index(4)] = [4, 99]
        self.score()
        pair = self.pairs[DRAFT, BATCHED, "pooled"]
        self.assertTrue(pair["identical"])
        self.assertFalse(pair["exact"])

    def test_equal_grades_do_not_hide_token_drift(self):
        row = self.rows[DRAFT, 0]
        row["ids"][0] = [0, 11, 99]
        self.score()
        self.assertEqual(self.totals[DRAFT, 0]["correct"], 23)
        self.assertEqual(self.totals[DRAFT, 0]["lost"], 0)
        self.assertEqual(self.totals[DRAFT, 0]["mismatch_target"], 1)
        self.assertFalse(self.pairs[TARGET, DRAFT, "pooled"]["exact"])

    def test_prefill_only_and_undefined_cost(self):
        for row in self.rows.values():
            row["ids"] = [[99]]*24
            if row["method"] in METHODS:
                row.update(rounds=[], steps=[[] for _ in range(24)])
            else:
                row["usage"] = [dict(rounds=0, proposed=0, accepted=0)]*24
        self.score()
        for row in self.totals.values():
            for field in ("gpu_s_correct", "acceptance_rate", "accepted_per_step", "slot_utilization",
                          "slot_time_utilization", "tail_fraction"):
                self.assertIsNone(row[field])
        self.assertTrue(all(r["correct_cost_saved_pct"] is None for r in self.pairs.values()))

    def test_rejects_incomplete_or_corrupt_rows(self):
        rows = list(self.rows.values())
        for sample in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                summarize(self.data, sample, grade)
        with self.assertRaises(ValueError):
            self.score(lambda i, ids: "unknown")
        for change in (dict(seconds=0), dict(seconds=float("nan")), dict(phase=True), dict(rounds=[]),
                       dict(indices=list(reversed(range(24)))), dict(inputs="bad"), dict(ids=[[99]]*23)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(self.data, [dict(rows[0], **change), *rows[1:]], grade)
