"""Exercise observable leakage, lineage and split invariants on small CPU fixtures."""
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from training import corpus_sources as source
from training.corpus_overlap import EvaluationIndex, Groups, digest, normalized
from training.prepare_corpus import assign, export, index_upstream, ingest, upstream_family


def record(text, source_name="plain", extra=()):
    return dict(source=source_name, conversations=[
        {"from": "system", "value": "Keep exact punctuation."},
        {"from": "human", "value": text}, {"from": "gpt", "value": "Original answer."}, *extra])


class CorpusPreparationTest(unittest.TestCase):
    def test_end_to_end(self):
        exam = "A gardener distributed seventeen silver coins among several children during the autumn festival."
        near = " ".join(f"colour{n}" for n in range(90))
        probe = EvaluationIndex()
        probe.add(exam, "held-out/item-seven")
        probe.build()
        turns = [{"from": "human", "value": "Please expand the answer."}, {"from": "gpt", "value": " Original! "}]
        rows = [
            ("a", record("Variant A", "meta-math/MetaMathQA")),
            ("b", record("Entirely different wording", "meta-math/MetaMathQA", [
                {"from": "human", "value": "First re-read this passage: " + exam + " Then think."}])),
            ("c", record("Another first user prompt", extra=[{"from": "human", "value": exam}])),
            ("d", record(near, extra=turns)), ("e", record(near.replace("colour61", "one"), extra=turns)),
            ("d-duplicate", record(near, extra=turns)), ("orphan", record("Missing lineage", "meta-math/MetaMathQA")),
            ("malformed", {"source": "plain", "conversations": [{"from": "gpt", "value": "no user"}]}),
            ("exact-across-source", record("Variant A", "plain")),
        ] + [(f"item-{i}", record(f"animal{i}")) for i in range(600)]
        lookup = lambda src, text: (["text:root"] if text in ("variant a", "entirely different wording") else [], None)
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            root = Path(tmp)
            groups = Groups(db)
            ingest(db, rows, probe, groups, lookup)
            assign(db, groups)
            report = export(db, root, small=8, medium=16)
            audit = {r["id"]: r for line in gzip.open(root / "disposition.jsonl.gz", "rt") for r in [json.loads(line)]}
            for key in ("a", "b", "c", "exact-across-source"):
                self.assertIsNone(audit[key]["split"])
                self.assertIn("held-out/item-seven", audit[key]["reason"])
            self.assertEqual(audit["d"]["group_id"], audit["e"]["group_id"])
            self.assertEqual(audit["d-duplicate"]["reason"], "duplicate-input-sequence")
            self.assertEqual(audit["orphan"]["reason"], "missing-upstream-family")
            self.assertEqual(audit["malformed"]["reason"], "irregular-role-order")
            self.assertEqual(len(report["split_rows"]), 4)
            full = (root / "train-full.jsonl").read_bytes().splitlines(keepends=True)
            self.assertEqual((root / "train-10k.jsonl").read_bytes(), b"".join(full[:8]))
            self.assertEqual((root / "train-100k.jsonl").read_bytes(), b"".join(full[:16]))
            groups_by_split = {}
            retained = {}
            for item in ("train-full", "test", "validation-selection", "validation-calibration"):
                rg = set()
                for row in map(json.loads, (root / (item + ".jsonl")).read_text().splitlines()):
                    retained[row["id"]] = row
                    rg.add(row["group_id"])
                for members in groups_by_split.values():
                    self.assertTrue(members.isdisjoint(rg))
                groups_by_split[item] = rg
            self.assertEqual(retained["d"]["original_conversations"], rows[3][1]["conversations"])
            self.assertEqual([m["role"] for m in retained["d"]["messages"]], ["system", "user"])
            self.assertEqual(len(retained), 602)

    def test_upstream_lineage_and_original_eval_witness(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        metadata = source.UPSTREAM
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            cache = Path(tmp)
            for name, _, _, _, _ in metadata:
                (cache / name).mkdir()
            meta = [{"query": "Restated arithmetic puzzle.", "original_question": "An unmodified exam question."}]
            meta.extend([{"query": "Held out sibling variant.", "original_question": "A differently worded original."},
                         {"query": "Another family member.", "original_question": "A differently worded original."}])
            (cache / metadata[0][0] / metadata[0][3]).write_text(json.dumps(meta))
            ui = [{"instruction": "An unmodified exam question.", "id": "a", "parent_id": None},
                  {"instruction": "step one", "id": "b", "parent_id": "a"},
                  {"instruction": "step two", "id": "c", "parent_id": "b"},
                  {"instruction": "Held out sibling variant.", "id": "x", "parent_id": "root"},
                  {"instruction": "Nonliteral sibling.", "id": "y", "parent_id": "root"}]
            pq.write_table(pa.Table.from_pylist(ui), cache / metadata[1][0] / metadata[1][3])
            idx = EvaluationIndex()
            idx.add("An unmodified exam question.", "held-out/original")
            idx.add("Held out sibling variant.", "held-out/sibling")
            idx.build()
            index_upstream(db, cache, idx)
            keys, hit = upstream_family(db, metadata[0][1], normalized(meta[0]["query"]))
            self.assertIn("held-out/original", hit)
            self.assertIn("text:" + digest(normalized(meta[0]["original_question"])), keys)
            keys, parent_hit = upstream_family(db, metadata[1][1], normalized("step two"))
            self.assertIn("held-out/original", parent_hit)
            self.assertEqual(set(keys), {"ui:a", "ui:b", "ui:c"})
            for src, query in [(metadata[0][1], "Another family member."), ("plain", "A differently worded original."),
                               (metadata[1][1], "Nonliteral sibling.")]:
                self.assertIn("held-out/sibling", upstream_family(db, src, normalized(query))[1])

    def test_bad_pinned_file_and_short_exam_substring(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "input").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                source.acquire(cache, [{"path": "input", "sha256": "7" * 64}], False)
        idx = EvaluationIndex()
        idx.add("write a poem", "generic")
        idx.build()
        self.assertIsNone(idx.match(normalized("could you write a poem about another topic")))
        self.assertIn("generic", idx.match(normalized("Write   a Poem")))


if __name__ == "__main__":
    unittest.main()
