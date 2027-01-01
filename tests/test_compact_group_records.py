"""Check private scoring, mirrored timings and grouped Compact tree drift on CPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from training.reuse import compact_group_records as study
from training.reuse.compact_group_records import BASE, GROUPED, METHODS, SERIAL, reconcile
from training.reuse.math_panel import CAP, Item
from training.reuse.packet_records import record, sequence


def tree(first, hits, added):
    guesses = list(range(10, 41))
    if hits:
        guesses[0] = first
    if hits == 2:
        guesses[16] = 3
    return [31, hits, added, 0, guesses, [first, 3]+[4]*30, [0]*16+[1]*15]


def panel(count=4):
    labels = range(4) if count == 4 else range(8, 32)
    data = dict(labels=list(map(str, labels)), count=count, cap=CAP, eos=[3],
                inputs=[[i] for i in labels], paths={"target": "local"}, methods=list(METHODS),
                layouts={m: list(layout) for m, layout in METHODS.items()})
    rows, audits = [], []
    for key in sequence(data["labels"], data["methods"]):
        rep, _, indices, method = key
        n = len(indices)
        events = []
        for i in indices:
            if i % 4 == 0:
                events.append([])
            elif method == SERIAL:
                events.append([[0, 0, 1, 0, [], [token], []] for token in (2, 3)])
            elif method == GROUPED and n == 4 and i % 4 == 1:
                events.append([tree(2, 0, 1), tree(3, 1, 1)])
            else:
                events.append([tree(2, 2, 2)])
        ids = [[1, 2, 3] if path else [3] for path in events]
        steps = [[event[:4] for event in path] for path in events]
        calls = max(map(len, steps))
        seconds = 1. if method == GROUPED and n == 4 else 2.
        rows.append(record(data, key, dict(ids=ids, steps=steps, calls=calls, seconds=seconds,
                                           first=[.1]*n, ready=[.5]*n)))
        if rep == 0:
            intervals = [["prefill", n, .1, .2, .3]]
            for j in range(calls):
                live = sum(len(path) > j for path in events)
                intervals.extend([name, live, .1, .2, .3]
                                 for name in ("proposal", "verifier", "readback", "commit"))
            audits.append(dict(method=method, indices=indices, ids=ids, events=events, intervals=intervals))
    return data, rows, audits


def mark(i, ids):
    return "correct" if i % 4 else "wrong"


def quartet(records, method):
    return next(row for row in records if row["method"] == method and len(row["indices"]) == 4)


class CompactGroupRecords(TestCase):
    def test_both_panels_and_cost_per_correct(self):
        for count in (4, 24):
            data, rows, audits = panel(count)
            result = reconcile(data, rows, audits, mark)
            quartets = count//4
            self.assertEqual((len(rows), len(audits)), (30*quartets, 15*quartets))
            stats = result["stats"]
            for metric in ("changed_advances", "changed_proposals"):
                self.assertEqual([d[metric] for d in stats["changes"]], [0, 0, quartets, 0, quartets])
            self.assertEqual(stats["measured"][0]["draft_scores"], 0)
            self.assertEqual(stats["measured"][-1]["draft_scores"], 8*quartets*7*151936)
            self.assertEqual(stats["measured"][-1]["calls"], 4*quartets)
            self.assertEqual([r["draft_head_calls"] for r in stats["measured"]],
                             [n*quartets for n in (0, 6, 6, 0, 6, 4)])
            total = result["totals"][-1]
            self.assertEqual(total["requests"], 2*count)
            self.assertEqual(total["correct"], 6*quartets)
            self.assertEqual(total["seconds"], 2*quartets)
            self.assertEqual(total["gpu_s_correct"], 1/3)
            self.assertEqual(total["tokens_s"], 10.)
            self.assertEqual(len(result["comparisons"]), 6)
            last = result["comparisons"][-1]
            self.assertEqual((last["before"], last["after"]), (BASE, GROUPED))
            self.assertEqual(last["elapsed_ratio"], 2.)
            self.assertEqual(last["correct_cost_saved_pct"], 50.)
            self.assertEqual(last["exact_win"], count == 24)
            self.assertTrue(all(row["exact_references"] for row in result["comparisons"]))

    def test_tree_only_change_and_zero_correct(self):
        data, rows, audits = panel()
        quartet(audits, GROUPED)["events"][2][0][4][-1] = 55
        result = reconcile(data, rows, audits, lambda *_: "wrong")
        change = result["stats"]["changes"][-1]
        self.assertEqual((change["changed_proposals"], change["changed_advances"]), (2, 1))
        self.assertTrue(all(t["gpu_s_correct"] is None for t in result["totals"]))
        self.assertTrue(all(c["correct_cost_saved_pct"] is None for c in result["comparisons"]))

    def test_reject_off_path_depth_and_shortlist_overflow(self):
        for parents, error in (([0]*17+[1]*14, "shortlist"),
                               ([0]*16+list(range(16, 31)), "seven slots")):
            data, rows, audits = panel()
            event = quartet(audits, GROUPED)["events"][1][0]
            event[6] = parents
            with self.assertRaisesRegex(ValueError, error):
                reconcile(data, rows, audits, mark)

    def test_reject_unpaired_or_inexact_runs(self):
        data, rows, audits = panel()
        with self.assertRaises(ValueError):
            reconcile(data, rows[:-1], audits, mark)
        with self.assertRaises(ValueError):
            reconcile(dict(data, labels=list("4567")), rows, audits, mark)
        quartet(audits, BASE)["events"][1][0][4][-1] = 55
        with self.assertRaisesRegex(ArithmeticError, "drift"):
            reconcile(data, rows, audits, mark)
        quartet(rows[::-1], GROUPED)["ids"][1][0] = 9
        with self.assertRaisesRegex(ArithmeticError, "diverged"):
            reconcile(data, rows, audits, mark)

    def test_private_grading_binds_prompt_order_and_audit_file(self):
        data, rows, audits = panel(24)
        items = [Item(i, [i], str(i)) for i in range(32)]
        tokenizer = Mock()
        tokenizer.decode.return_value = r"\boxed{8}"
        loader = Mock(return_value=tokenizer)
        module = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=loader))
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", transformers=module), \
                patch.object(study, "verified", return_value=items):
            args = SimpleNamespace(root=None, study=None, out=Path(tmp))
            path = args.out/"paths.jsonl"
            path.write_text("".join(json.dumps(row)+"\n" for row in audits))
            result = study.score(args, data, rows)
            loader.assert_called_once_with("local", local_files_only=True, trust_remote_code=False)
            self.assertEqual(result["paths"], study.sha_file(path))
            self.assertTrue(all(t["correct"] == 2 for t in result["totals"]))
            data["inputs"].reverse()
            with self.assertRaisesRegex(ValueError, "private panel"):
                study.score(args, data, rows)
