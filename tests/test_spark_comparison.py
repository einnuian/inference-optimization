"""Distinguish the best fixed policy from switching with future information."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from training.candidate_retention import write_json
from training.reuse import spark_comparison as c


def fixture():
    t = [dict.fromkeys(c.BOUNDS, 1) for _ in range(6)]
    t[0]["suffix"] = 3
    t[3]["confidence"] = 3
    row = dict(index=0, length=7, stopped=True, prompt="p", answer="a")
    paths = c.routes(t, 7)
    old = dict(row, paths={"dspark": {k: paths[k] for k in c.LOOKUP}})
    new = dict(row, paths={"dspark": {k: paths[k] for k in ("chain", *c.RULES)}})
    return old, new, dict(row, advances=t)


class ComparisonTest(TestCase):
    def test_one_fixed_rule_cannot_always_match_switching(self):
        row = c.one(*fixture())
        self.assertEqual((row["original"], row["suffix"], row["confidence"]), (6, 4, 4))
        self.assertEqual((row["best_one"], row["lookup"], row["ranking"], row["either"]),
                         (4, 4, 4, 2))
        self.assertTrue(all(v for k, v in row.items() if k.startswith("same_")))

    def test_pairs_detect_a_changed_path_at_equal_count(self):
        old, new, table = fixture()
        old["paths"]["dspark"]["suffix"] = [1, 1, 1, 3]
        row = c.one(old, new, table)
        self.assertEqual(row["same_lookup_suffix"], 0)
        with self.assertRaises(ValueError):
            c.one(old, new, dict(table, length=5))
        table["advances"][5]["original"] = 3
        with self.assertRaises(ValueError):
            c.one(old, new, table)

    def test_changes_resample_complete_conversations(self):
        r = c.one(*fixture())
        data = [dict(r, case=i+1) for i in range(64)]
        a = c.paired(data)
        self.assertEqual(len(a), 13)
        row, = [d for d in a if d["method"] == "confidence" and d["reference"] == "original"]
        self.assertAlmostEqual(row["low"], 100/3)
        self.assertEqual(row["fewer"], 64)
        with self.assertRaises(ValueError):
            c.paired(data[::-1])

    def test_receipts_bind_both_earlier_jobs(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            file = folder/"progress.jsonl"
            file.write_text('{"index":0,"answer":"a"}\n')
            answer = c.digest(["a"])
            meta = dict(release=c.RELEASE, teacher=c.TARGET, dspark=c.WEIGHTS["dspark"],
                        part="even", cap=c.CAP, prompts=c.EXPECTED_INPUTS, sample=c.EXPECTED_ROWS,
                        torch="2.9.1+cu126", threads=16, answers=answer,
                        earlier=c.RECEIPTS[0], later=c.RECEIPTS[2], sha256=c.sha_file(file))
            with patch.object(c, "SIZE", 2), patch.dict(c.EXPECTED, even=answer):
                def save(**changes):
                    write_json(folder/"complete.json", dict(meta, **changes))
                save()
                self.assertEqual(len(c.half(folder, 0)), 1)
                for change in (dict(earlier=c.RECEIPTS[2]), dict(threads=8), dict(torch="bad")):
                    save(**change)
                    with self.assertRaises(ValueError):
                        c.half(folder, 0)
                file.write_text('{"index":1,"answer":"a"}\n')
                save(sha256=c.sha_file(file))
                with self.assertRaisesRegex(ValueError, "parity"):
                    c.half(folder, 0)
