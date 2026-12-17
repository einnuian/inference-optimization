"""Charge each isolated deployment once and enforce the mirrored profile."""
from unittest import TestCase

from training.reuse import score_deploy_report as stats
from training.reuse.artifacts import digest
from training.reuse.native_panel import make_record


def fixtures():
    data = dict(count=8, profile="scores", workload="gsm8k", inputs=[[j, 9] for j in range(8)],
                cap=128, eos=[10])
    blocks, rows = [], []
    c = stats.Config()
    for rep, pos, (name, p) in stats.schedule():
        label = name+"/"+p
        base = 100
        matrix = 2*c.vocab*c.width if name in stats.DIRECT else 0
        history = (2*c.vocab+20)*c.window if name == stats.REUSE else 0
        ready = base+matrix+history
        transfer = 1. if name in stats.SOURCES else 0.
        blocks.append(dict(method=label, position=pos, repeat=rep, base_bytes=base, ready_bytes=ready,
                           projection_bytes=matrix, history_bytes=history, setup_peak_bytes=ready+20,
                           warm_peak_bytes=ready+100, resident_bytes=ready+2, request_peak_bytes=ready+35,
                           request_reserved_bytes=ready+175, released_bytes=100+rep, transfer_s=transfer,
                           build_s=transfer+float(matrix > 0)*2,
                           capture_s=float(p in stats.GRAPH), warm=["a"*64, "b"*64]))
        for j, i in enumerate(stats.order(rep)):
            duration = 1.5 if matrix else 2.
            rows.append(make_record(label, rep, i, j, duration, [i, 10], data, rounds=1, accepted=0,
                                    trace=digest([i])))
    return data, blocks, rows


class DeployReport(TestCase):
    def test_charge_rebuild_and_count_prompts(self):
        data, blocks, rows = fixtures()
        tab = stats.summarize(data, blocks, rows, lambda i, ids: "correct" if i < 6 else "wrong")
        self.assertEqual(len(tab["summary"]), 27)
        self.assertEqual(len(tab["deployments"]), 108)
        selected = [x for x in tab["deployments"] if x["method"] == "compact-cached/graph-7"]
        self.assertEqual([x["direct_first"] for x in selected], [1, 0, 0, 1])
        for r in selected:
            self.assertEqual(r["correct"], 6)
            self.assertEqual(r["gpu_s_per_correct"], 2)
            self.assertAlmostEqual(r["charged_s_per_correct"], 17/6)
            self.assertEqual(r["extra_setup_s"], 2)
            self.assertEqual(r["saved_after_setup_s"], 2)
            self.assertEqual(r["first_faster_request_count"], 5)
        combined, = [x for x in tab["summary"] if x["method"] == selected[0]["method"]]
        self.assertEqual([combined[k] for k in ("drift_bytes_median", "correct", "distinct_prompts",
                                               "attempts", "faster_after_setup")], [1.5, 24, 8, 32, 4])

    def test_different_native_answers_are_visible_and_zero_correct_stays_undefined(self):
        data, blocks, rows = fixtures()
        native = next(r for r in rows if r["method"] == "compact/native" and r["repeat"] == 2)
        native["ids"] = [66, 10]
        for r in rows:
            r["seconds"] = 1
        tab = stats.summarize(data, blocks, rows, lambda *_: "wrong")
        self.assertEqual(sum(r["same_as_serial"] for r in tab["deployments"]), 863)
        for r in tab["deployments"]:
            self.assertEqual(r["first_faster_request_count"], "")
            self.assertEqual(r["gpu_s_per_correct"], "")

    def test_changed_peak_order_or_duration(self):
        data, blocks, rows = fixtures()
        with self.assertRaises(ValueError):
            stats.checked(data, blocks, rows[:-1])
        for field in ("setup_peak_bytes", "warm_peak_bytes", "request_peak_bytes", "resident_bytes",
                      "request_reserved_bytes", "base_bytes", "released_bytes", "history_bytes",
                      "projection_bytes", "transfer_s", "capture_s", "build_s", "position", "repeat"):
            old = blocks[0][field]
            blocks[0][field] = -1
            with self.assertRaises(ValueError, msg=field):
                stats.checked(data, blocks, rows)
            blocks[0][field] = old
        for field, value in (("seconds", float("inf")), ("trace", "x"), ("index", 15), ("ids", [9])):
            old = rows[0][field]
            rows[0][field] = value
            with self.assertRaises(ValueError):
                stats.checked(data, blocks, rows)
            rows[0][field] = old

    def test_detect_changed_draft_trace_and_tokens(self):
        data, blocks, rows = fixtures()
        row = next(r for r in rows if r["method"] == "compact/fresh")
        row["trace"] = "c"*64
        with self.assertRaisesRegex(ValueError, "proposal"):
            stats.checked(data, blocks, rows)
        row["ids"] = [100, 10]
        with self.assertRaisesRegex(ValueError, "Output"):
            stats.checked(data, blocks, rows)
