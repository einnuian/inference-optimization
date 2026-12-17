"""Exercise the frozen reply audit with one small, fully checksummed generation export."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training import completed_corpus as corpus
from training.reuse import shared_lineage as lineage


def fixture(folder, *, same_prompt=False):
    raw = folder / "original-screen"
    shard = folder / "generation/sample"
    raw.mkdir(parents=True)
    shard.mkdir(parents=True)
    # Two selection groups survive. The original builder moves one into training.
    rows = [dict(id=f"r{i}", conversation_id=f"c{i}", group_id=f"g{i}", source="test",
                 target_revision=lineage.TARGET, tokenizer_revision=lineage.TARGET,
                 split=corpus.VAL, prompt_ids=[1 if same_prompt else i], completion_ids=[2, 3],
                 assistant_loss_mask=[0, 1, 1]) for i in range(3)]
    lines = [json.dumps(row) + "\n" for row in rows]
    (shard / "turns.jsonl").write_text("".join(lines))
    (shard / "skips.jsonl").touch()
    files = {p.name: corpus.HASH(p) for p in shard.iterdir()}
    corpus.write_json(shard / "manifest.json", dict(identity=dict(split=corpus.VAL), files=files,
                                                  conversations=3, counts={"generated": 3}))
    digest = corpus.HASH(shard / "manifest.json")
    receipt = shard.with_name("sample-generation-audit.json")
    corpus.write_json(receipt, dict(status="passed", files=files, split=corpus.VAL,
                                    generation_manifest_sha256=digest, counts={"generated": 3}))
    source = dict(export="generation/sample", manifest_sha256=digest, conversations=3,
                  generation_audit_sha256=corpus.HASH(receipt))
    corpus.write_json(folder / "source-inventory.json", dict(sources=[source]))
    (raw / "train.jsonl").touch()
    (raw / "validation-selection.jsonl").write_text("".join(lines[:2]))
    corpus.write_json(raw / "excluded-turns.jsonl", dict(turn_id="r2", group_id="g2"))
    export = dict(directory=str(shard), manifest_sha256=digest, counts={"generated": 3})
    core = dict(format=1, generation_policy={"test": True}, frozen_benchmark_inventory_sha256="test",
                target_revision=lineage.TARGET)
    report = dict(generation_exports=[export], core=core, splits=[corpus.TRAIN, corpus.VAL],
                  coverage_status="registered-native-protocol", files={p.name: corpus.HASH(p) for p in raw.iterdir()})
    corpus.write_json(raw / "manifest.json", report)
    corpus.derive(folder, report)


class SharedLineageTests(unittest.TestCase):
    def prepare(self, **kwargs):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root / "data" / corpus.RUNG
        fixture(self.folder, **kwargs)
        pins = patch.multiple(lineage, EXPORTS=1, DATA_SHA=corpus.HASH(self.folder / "manifest.json"))
        pins.start()
        self.addCleanup(pins.stop)

    def test_only_final_training_replies_receive_origins(self):
        self.prepare()
        audit = lineage.verify_local(self.root)
        self.assertEqual(audit["turns"], [1, 1])
        self.assertEqual(audit["shared_exports"], 1)
        self.assertEqual(audit["excluded_turns"], 1)
        self.assertNotIn("completion_ids", json.dumps(audit))
        training = json.loads((self.folder / "train.jsonl").read_bytes())
        shard = "generation/sample/turns.jsonl"
        self.assertEqual(lineage.local_origins(self.root), {
            training["id"]: dict(shard=shard, sha256=corpus.HASH(self.folder / shard))})

    def test_changed_files_fail(self):
        self.prepare()
        for name in ("train.jsonl", "validation-selection.jsonl", "group-assignments.jsonl",
                     "generation/sample/turns.jsonl", "original-screen/excluded-turns.jsonl", "manifest.json"):
            with self.subTest(file=name):
                path = self.folder / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "checksum differs|manifest changed"):
                    lineage.local_origins(self.root)
                path.write_bytes(original)

    def test_cross_split_prompt_rejected_even_with_distinct_groups(self):
        self.prepare(same_prompt=True)
        with self.assertRaisesRegex(ValueError, "prompt occurs"):
            lineage.verify_local(self.root)


if __name__ == "__main__":
    unittest.main()
