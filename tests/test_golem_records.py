"""Exercise Golem packet validation with small CPU-only tree traces."""
from copy import deepcopy
from unittest import TestCase

from training.reuse.golem_records import verify
from training.reuse.packet_records import record, sequence, verify as verify_packet


METHODS = ["serial", "base", "batched"]


def tree(first, hits, added):
    guesses = list(range(10, 41))
    guesses[:hits] = list(range(first, first+hits))
    return [31, hits, added, 0, guesses, [first, 3]+[4]*30, list(range(31))]


def example(*, changed="batched", count=4):
    data = dict(labels=list(range(count)), inputs=[[i] for i in range(count)], methods=METHODS,
                layouts=dict(serial=[1, False], base=[32, True], batched=[32, True]), cap=3, eos=[3])
    rows, audits = [], []
    for key in sequence(data["labels"], METHODS):
        rep, _, group, name = key
        size = len(group)
        ids, events = [], []
        for i in group:
            ids.append([1, 2, 3] if i % 4 else [3])
            if i % 4 == 0:
                path = []
            elif name == "serial":
                path = [[0, 0, 1, 0, [], [t], []] for t in (2, 3)]
            elif name == changed and size == 4 and i % 4 == 1:
                path = [tree(2, 0, 1), tree(3, 1, 1)]
            else:
                path = [tree(2, 2, 2)]
            events.append(path)
        steps = [[s[:4] for s in path] for path in events]
        result = dict(first=[.1]*size, ready=[.5]*size, seconds=1., calls=max(map(len, steps)),
                      ids=ids, steps=steps)
        rows.append(record(data, key, result))
        if rep == 0:
            audits.append(dict(method=name, indices=group.copy(), ids=deepcopy(ids),
                               events=events, extra="ignored"))
    return data, rows, audits


def group_row(rows, method, repeat=0):
    return next(r for r in rows if r["method"] == method and len(r["indices"]) == 4
                and r.get("repeat", 0) == repeat)


class GolemRecords(TestCase):
    def test_batched_drift_and_accounting(self):
        data, rows, audits = example(count=8)
        summary = verify(data, rows, audits, *METHODS)
        serial, base, batched, serial4, base4, batched4 = summary["measured"]
        self.assertEqual([serial["calls"], serial4["calls"]], [24, 8])
        self.assertIsNone(serial["acceptance_rate"])
        self.assertEqual([base["calls"], batched["calls"], base4["calls"]], [12, 12, 4])
        self.assertEqual(batched4, dict(method="batched", concurrency=4, requests=16,
                                        calls=8, request_steps=16, proposed=496, accepted=20, advanced=24,
                                        accepted_per_step=1.25, acceptance_rate=20/496))
        changes = summary["changes"]
        self.assertEqual([r["changed_advances"] for r in changes], [0, 0, 2, 0, 2])
        self.assertEqual(changes[-1], dict(left_method="base", right_method="batched",
                                           left_concurrency=4, right_concurrency=4,
                                           changed_proposals=2, changed_advances=2,
                                           calls_delta=4, accepted_delta=-4))
        with self.assertRaises(ArithmeticError):
            verify_packet(data, rows, "serial", dict(serial=0, base=31, batched=31))

    def test_prefill_only(self):
        data, rows, audits = example()
        for row in rows + audits:
            n = len(row["indices"])
            row["ids"] = [[3] for _ in range(n)]
            if "steps" in row:
                row.update(steps=[[] for _ in range(n)], calls=0)
            else:
                row["events"] = [[] for _ in range(n)]
        for item in verify(data, rows, audits, *METHODS)["measured"]:
            self.assertEqual(item["calls"], 0)
            self.assertIsNone(item["accepted_per_step"])
            self.assertIsNone(item["acceptance_rate"])

    def test_only_batched_four_can_change_proposals(self):
        data, rows, audits = example(changed=None)
        self.assertFalse(any(c["changed_proposals"] for c in verify(data, rows, audits, *METHODS)["changes"]))
        group_row(audits, "batched")["events"][1][0][4][-1] = 99
        change = verify(data, rows, audits, *METHODS)["changes"][-1]
        self.assertEqual([change["changed_proposals"], change["changed_advances"]], [1, 0])
        group_row(audits, "base")["events"][1][0][4][-1] = 99
        with self.assertRaises(ArithmeticError):
            verify(data, rows, audits, *METHODS)
        single = next(r for r in audits if r["method"] == "base" and r["indices"] == [1])
        single["events"][0][0][4][-1] = 99
        with self.assertRaises(ArithmeticError):
            verify(data, rows, audits, *METHODS)

    def test_reject_changed_off_path_decision(self):
        data, rows, audits = example()
        group_row(audits, "base")["events"][1][0][5][-1] = 99
        with self.assertRaises(ArithmeticError):
            verify(data, rows, audits, *METHODS)

    def test_reject_baseline_advance_drift(self):
        with self.assertRaises(ArithmeticError):
            verify(*example(changed="base"), *METHODS)

    def test_visible_token_parity(self):
        for method in METHODS:
            for source in ("first", "repeat", "audit"):
                with self.subTest(method=method, source=source):
                    data, rows, audits = example()
                    target = group_row(audits if source == "audit" else rows, method, int(source == "repeat"))
                    target["ids"][1][0] = 9
                    with self.assertRaises(ArithmeticError):
                        verify(data, rows, audits, *METHODS)

    def test_reconcile_repeats_and_audit(self):
        data, rows, audits = example()
        for repeat in (1, 0):
            group_row(rows, "batched", repeat)["steps"][1][-1][1] = 0
            with self.assertRaises(ArithmeticError):
                verify(data, rows, audits, *METHODS)

    def test_invalid_schedule_and_topology(self):
        data, rows, audits = example()
        for bad in (audits[::-1], audits[:-1], audits+audits[:1]):
            with self.assertRaises(ValueError):
                verify(data, rows, bad, *METHODS)
        with self.assertRaises(ValueError):
            verify(data, rows[:-1], audits, *METHODS)
        for column, value in ((4, -1), (5, 151936), (6, 31)):
            bad = deepcopy(audits)
            group_row(bad, "batched")["events"][1][0][column][-1] = value
            with self.assertRaises(ValueError):
                verify(data, rows, bad, *METHODS)
        group_row(audits, "batched")["events"][1][0][5][0] = 8
        with self.assertRaises(AssertionError):
            verify(data, rows, audits, *METHODS)

    def test_invalid_types_and_layouts(self):
        data, rows, audits = example()
        for change in (dict(repeat=False), dict(calls=True), dict(indices=[False]), dict(steps=[""])):
            with self.assertRaises(ValueError):
                verify(data, [dict(rows[0], **change)]+rows[1:], audits, *METHODS)
        for change in (dict(events=[""]), dict(ids=[[3.]]), dict(events=[])):
            with self.assertRaises(ValueError):
                verify(data, rows, [dict(audits[0], **change)]+audits[1:], *METHODS)
        for layout in ([32, 1], [32, False], [31, True]):
            data["layouts"]["batched"] = layout
            with self.assertRaises(ValueError):
                verify(data, rows, audits, *METHODS)
