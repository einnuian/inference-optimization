from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from training import corpus_speed, hydrate_speed


class Vendor:
    @staticmethod
    def _convert_row(row, config, output_format):
        return {**{k: v for k, v in row.items() if k != "turns"},
                "messages": [dict(role="user", content=s) for s in row["turns"]]}


class Resolver:
    def __init__(self, granted):
        self.granted = granted
        self.calls = []

    def _fetch_all_turns_data(self, row, config):
        self.calls.append(row["question_id"])
        if row["turns"] == [corpus_speed.MASK]:
            if not self.granted:
                class GatedRepoError(Exception):
                    pass
                raise GatedRepoError()
            row["turns"] = ["Restored question " + row["question_id"]]
        return row


class SpeedHydrationTest(unittest.TestCase):
    def test_resume_partial_source_and_verify_every_pinned_id(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            root = Path(tmp)
            raw = root / "fixture.parquet"
            rows = [{"question_id": str(i), "src_id": str(10 + i), "source": "restricted" if i < 2 else "public",
                     "category": "math", "turns": [corpus_speed.MASK if i < 2 else "original public text"]}
                    for i in range(4)]
            pq.write_table(pa.Table.from_pylist(rows), raw)
            hydrate_speed.bind(db, {"revision": "x"})
            resolver = Resolver(False)
            failures = hydrate_speed.stage_config(db, raw, "fixture", Vendor, resolver, {}, lambda: False)
            self.assertEqual(resolver.calls, ["0", "2", "3"])
            self.assertEqual(failures, [dict(source="restricted", reason="access-denied", rows=2)])
            with patch.dict(corpus_speed.CONFIGS, fixture=(4, "unused")):
                with self.assertRaises(ValueError):
                    hydrate_speed.verify_export(db, raw, "fixture", root)
                self.assertFalse((root / "fixture.jsonl").exists())
                resolver = Resolver(True)
                self.assertEqual(hydrate_speed.stage_config(db, raw, "fixture", Vendor, resolver, {}, lambda: False), [])
                self.assertEqual(resolver.calls, ["0", "1"])
                report = hydrate_speed.verify_export(db, raw, "fixture", root)
                self.assertEqual((report["rows"], report["turns"], report["original_masked_rows"]), (4, 4, 2))
                self.assertEqual(report, hydrate_speed.verify_export(db, raw, "fixture", root))
                (root / "fixture.jsonl").write_text("changed")
                with self.assertRaises(ValueError):
                    hydrate_speed.verify_export(db, raw, "fixture", root)
            with self.assertRaises(ValueError):
                hydrate_speed.bind(db, {"revision": "y"})


if __name__ == "__main__":
    unittest.main()
