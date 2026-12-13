"""Preserve the previous sample, remove used groups and lock reproducible anchors."""
import unittest

from training.reuse.artifacts import digest
from training.reuse.branch_panel import REGISTER, SIZE, panel_rows
from training.reuse.validation_sample import choose, identity
from test_ranking_probe import turn


def fixture():
    valid = [dict(turn(i), completion_ids=[i+1, 2, 3, 4, 5]) for i in range(76)]
    old = [("selection", 0), ("additional", 1)]
    extended = choose(valid, [0, 1], {digest(valid[2]["prompt_ids"])}, count=SIZE+7)
    return valid, extended, old


def check(data, blocked=()):
    valid, selected, old = data
    origins = {r["id"]: (i % 2, identity(r)) for i, r in enumerate(valid)}
    return panel_rows(valid, selected, old, blocked, origins, {0})


class TestBranchPanel(unittest.TestCase):
    def test_fixed_order_and_cut(self):
        valid, selected, old = fixture()
        first = choose(valid, [0, 1], {digest(valid[2]["prompt_ids"])})
        self.assertEqual(selected[:SIZE], first)
        counts, rows = check((valid, selected, old))
        self.assertEqual(counts["prior_turns"], SIZE+2)
        self.assertEqual(counts["prior_groups"], SIZE+2)
        self.assertEqual(len(rows), 7)
        self.assertEqual(counts["shared_training_exports"], len({r["shard"] for r in rows} & {0}))
        self.assertEqual(REGISTER["primary"], "history_minus_dense_first_eight")
        for r in rows:
            record = valid[r["index"]]
            self.assertEqual(r["prefix"], digest(record["prompt_ids"]+record["completion_ids"][:r["cut"]]))
            self.assertEqual(r["limit"], 5-r["cut"])
            self.assertTrue({"prompt_ids", "completion_ids", "gold"}.isdisjoint(r))
        self.assertEqual((counts, rows), check(fixture()))

    def test_reject_reused_or_changed_members(self):
        for field, key in (("group_id", "group"), ("conversation_id", "conversation"),
                           ("prompt_ids", "prompt")):
            for index in (0, 1, 2, 3):
                valid, selected, old = fixture()
                r = selected[-1]
                earlier = valid[(0, 1, selected[0]["index"], selected[-2]["index"])[index]]
                valid[r["index"]][field] = earlier[field]
                r[key] = digest(earlier[field])
                with self.subTest(field=field, prior=index), self.assertRaisesRegex(ValueError, "Repeated"):
                    check((valid, selected, old))
        data = fixture()
        with self.assertRaisesRegex(ValueError, "Repeated"):
            check(data, [data[1][-1]["prompt"]])
        data[1][-1]["prompt"] = "0"*64
        with self.assertRaisesRegex(ValueError, "changed"):
            check(data)
