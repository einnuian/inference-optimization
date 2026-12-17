from collections import Counter
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from training.corpus_overlap import EvaluationIndex, Groups
from training.prepare_corpus import SPLIT_WEIGHTS, assign, export, ingest, prompt_length_bin


class GroupStratificationTest(unittest.TestCase):
    def test_group_boundary_and_source_length_balance(self):
        corpus = []
        lineage = {}
        for source in ("math", "chat"):
            for length in (3, 40):
                for i in range(200):
                    prompt = " ".join(f"{source}{length}r{i}w{j}" for j in range(length))
                    lineage[prompt] = [f"family/{source}/{length}/{i // 4}"]
                    row = dict(source=source, conversations=[{"from":"human", "value":prompt}])
                    corpus.append((f"{source}/{length}/{i}", row))
        index = EvaluationIndex()
        index.add("Sealed exam fixture", "held-out/1")
        index.build()
        with sqlite3.connect(":memory:") as db, tempfile.TemporaryDirectory() as tmp:
            groups = Groups(db)
            ingest(db, corpus, index, groups, lambda src, text: (lineage[text], None))
            assign(db, groups)
            dest = Path(tmp)
            report = export(db, dest, small=5, medium=29)
            full = (dest / "train-full.jsonl").read_bytes().splitlines(keepends=True)
            self.assertEqual(report["nested_rows"], {"train-10k":8, "train-100k":32})
            for name, count in report["nested_rows"].items():
                data = (dest / (name + ".jsonl")).read_bytes()
                self.assertEqual(data, b"".join(full[:count]))
                by_group = Counter(json.loads(row)["group_id"] for row in data.splitlines())
                self.assertTrue(all(n == 4 for n in by_group.values()))
            for src in ("math","chat"):
                for length in (3,40):
                    length_bin = prompt_length_bin(length)
                    for split, weight in SPLIT_WEIGHTS.items():
                        rows = report["split_strata_rows"].get(f"{split}/{src}/{length_bin}", 0)
                        self.assertLessEqual(abs(rows - 200*weight/40), 4)
                    self.assertEqual(report["nested_strata_rows"][f"train-100k/{src}/{length_bin}"], 8)
            for (split_count,) in db.execute(
                    "SELECT COUNT(DISTINCT split) FROM records GROUP BY group_id"):
                self.assertEqual(split_count, 1)
