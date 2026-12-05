from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from training import completed_corpus as builder
from training import regenerate_turns, screen_generated as sg
from training.cluster.unattended_training import input_data


class CompletedCorpusTests(unittest.TestCase):
    def test_frozen_snapshot_excludes_unfinished_turns_without_modifying_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "live.sqlite"
            identity = {"split": "train", "start_index": 0, "stop_index": 10}
            with closing(sqlite3.connect(state)) as db:
                regenerate_turns.bind(db, identity)
                with db:
                    regenerate_turns.save(db, 2, 1, "generated", {"conversation_id": "finished"})
                    regenerate_turns.save(db, 2, 3, "skipped", {"conversation_id": "finished"})
                    db.execute("INSERT INTO finished VALUES(2,'finished')")
                    regenerate_turns.save(db, 5, 1, "generated", {"conversation_id": "partial"})
                initial_hash = builder.HASH(state)
                manifest, membership, info = builder.completed_snapshot(state, root / "copy", root)
                self.assertEqual(manifest["identity"], identity)
                self.assertEqual(manifest["counts"], {"generated": 1, "skipped": 1})
                self.assertEqual(membership, [(2, "finished")])
                self.assertEqual(info["omitted_unfinished_turns"], 1)
                self.assertEqual(len(info["snapshot_sha256"]), 64)
                self.assertEqual(builder.HASH(state), initial_hash)
                self.assertEqual(db.execute("SELECT count(*) FROM turns").fetchone()[0], 3)
                self.assertEqual(json.loads((root / "copy/turns.jsonl").read_bytes())["conversation_id"], "finished")

    def test_unrepresented_or_wrong_original_finished_row_aborts(self):
        with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
            sg.create_tables(db)
            db.execute("CREATE TABLE frozen(cid TEXT PRIMARY KEY) WITHOUT ROWID")
            db.execute("INSERT INTO conversations VALUES('a','G','source','train',7,'[1]',1)")
            db.execute("INSERT INTO shard_seen VALUES('a')")
            membership = Path(tmp) / "finished.jsonl"
            for data in ([6, "a"], [7, "different"]):
                membership.write_bytes(sg.encode(data) + b"\n")
                with self.assertRaisesRegex(ValueError, "Finished IDs"):
                    builder.check_shard_membership(db, "train", membership, {"start_index": 0})
            membership.write_bytes(sg.encode([7, "a"]) + b"\n")
            builder.check_shard_membership(db, "train", membership, {"start_index": 0})
            self.assertEqual(db.execute("SELECT cid FROM frozen").fetchall(), [("a",)])

    def test_assignment_protects_old_training_and_stratifies_by_unique_conversations(self):
        groups = {f"exposed-{i}": ("train", Counter({"math": 1, "code": 1})) for i in range(20)}
        groups.update({f"old-val-{i}": ("validation_selection", Counter({"math": 1, "code": 1})) for i in range(30)})
        assignments, target = builder.group_assignment(groups)
        self.assertEqual(target, 10)
        self.assertEqual(set(assignments), set(groups))
        self.assertTrue(all(assignments[f"exposed-{i}"] == "train" for i in range(20)))
        selected = [group for group, split in assignments.items() if split != "train"]
        self.assertEqual(len(selected), 5)
        self.assertEqual(builder.group_assignment(dict(reversed(list(groups.items())))), (assignments, target))
        counts = Counter()
        for group in selected:
            counts.update(groups[group][1])
        self.assertEqual(counts, {"math": 5, "code": 5})

    def test_calibration_input_fails_before_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exports = []
            for split in (builder.TRAIN, builder.VAL, "validation_calibration"):
                path = root / split
                path.mkdir()
                builder.write_json(path / "manifest.json", {"identity": {"split": split}})
                exports.append((path, "unused", None))
            with self.assertRaisesRegex(ValueError, "source splits"):
                builder.screen_completed(root, root, root, root, exports, [], {})

    def test_reopen_preserves_conflicting_external_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / builder.RUNG
            receipt = root / (builder.RUNG + "-training-inputs.json")
            builder.write_json(receipt, {"previous": True})
            original = receipt.read_bytes()
            with self.assertRaisesRegex(ValueError, "without its corpus"):
                builder.build(root, dest)
            dest.mkdir()
            builder.write_json(dest / "manifest.json", {})
            builder.write_json(dest / "training-inputs.json", {"new": True})
            with self.assertRaisesRegex(ValueError, "Conflicting external"):
                builder.build(root, dest)
            self.assertEqual(receipt.read_bytes(), original)

    def test_reopen_rechecks_original_screen_and_generation_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "original-screen"
            export = root / "generation/sqlite/a"
            raw.mkdir()
            export.mkdir(parents=True)
            paths = [export / "turns.jsonl", export / "skips.jsonl", export / "finished.jsonl", raw / "train.jsonl"]
            for path in paths:
                path.write_text(path.name)
            files = {name: builder.HASH(export / name) for name in ("turns.jsonl", "skips.jsonl")}
            manifest = dict(files=files, counts={"generated": 1, "skipped": 0}, conversations=1, identity={"split": builder.TRAIN})
            builder.write_json(export / "manifest.json", manifest)
            digest = builder.HASH(export / "manifest.json")
            audit_file = export.with_name("a-generation-audit.json")
            audit = dict(files=files, counts=manifest["counts"], generation_manifest_sha256=digest, split=builder.TRAIN, status="passed")
            builder.write_json(audit_file, audit)
            source = dict(export="generation/sqlite/a", finished_ids_sha256=builder.HASH(export / "finished.jsonl"),
                          conversations=1, manifest_sha256=digest, generation_audit_sha256=builder.HASH(audit_file))
            builder.write_json(root / "source-inventory.json", dict(sources=[source]))
            claims = [dict(directory=str(export), manifest_sha256=digest)]
            builder.write_json(raw / "manifest.json", dict(core={}, splits=[builder.TRAIN, builder.VAL],
                               generation_exports=claims, files={"train.jsonl": builder.HASH(raw / "train.jsonl")}))
            report = dict(core={}, generation_exports=claims, original_screen_manifest_sha256=builder.HASH(raw / "manifest.json"),
                          files={"source-inventory.json": builder.HASH(root / "source-inventory.json")})
            builder.verify_lineage(root, report)
            for path in paths + [export / "manifest.json", audit_file, raw / "manifest.json", root / "source-inventory.json"]:
                with self.subTest(file=path):
                    original = path.read_bytes()
                    path.write_bytes(original + b"changed")
                    with self.assertRaisesRegex(ValueError, "checksum differs"):
                        builder.verify_lineage(root, report)
                    path.write_bytes(original)


    def test_derived_training_receipt_and_lineage_through_real_trainer_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "local-round1"
            raw = stage / "original-screen"
            raw.mkdir(parents=True)
            splits = ["train", "validation_selection"]
            report = dict(core=dict(format=1, target_revision=builder.data_stages.TEACHER,
                                    generation_policy={"test_fixture": True}, frozen_benchmark_inventory_sha256="test"),
                          splits=splits, coverage_status="registered-native-protocol", generation_exports=[{"directory": "synthetic-fixture"}],
                          files={})
            original_lines = {}
            for split in splits:
                name = sg.SPLITS[split] + ".jsonl"
                with (raw / name).open("wb") as stream:
                    for i in range(10):
                        cid = f"{split}-{i}"
                        for pos in (1, 3):
                            row = dict(id=f"{cid}/assistant/{pos}", conversation_id=cid, group_id=f"{split}-{i // 2}",
                                       source="synthetic", split=split, prompt_ids=[1], completion_ids=[2, 3],
                                       assistant_loss_mask=[0, 1, 1], target_revision=builder.data_stages.TEACHER,
                                       tokenizer_revision=builder.data_stages.TEACHER)
                            line = sg.encode(row) + b"\n"
                            original_lines[row["id"]] = line
                            stream.write(line)
                report["files"][name] = builder.HASH(raw / name)
            builder.write_json(raw / "manifest.json", report)
            builder.write_json(stage / "source-inventory.json", {})
            derived = builder.derive(stage, report)
            receipt = builder.training_receipt(stage, derived)
            builder.data_stages.write_receipt(root / "local-round1-training-inputs.json", receipt)
            self.assertEqual(input_data(root, stage), receipt)
            self.assertEqual(receipt["training_eligibility"]["eligible_conversations"], 18)
            self.assertEqual(receipt["selection_turns"], 4)
            final_groups = {}
            for split in splits:
                for line in (stage / (sg.SPLITS[split] + ".jsonl")).read_bytes().splitlines():
                    item = json.loads(line)
                    self.assertEqual(final_groups.setdefault(item["group_id"], split), split)
                    original = original_lines.pop(item["id"])
                    self.assertEqual(item.pop("original_turn_sha256"), hashlib.sha256(original).hexdigest())
                    item["split"] = item.pop("original_split")
                    self.assertEqual(item, json.loads(original))
            self.assertEqual(original_lines, {})


if __name__ == "__main__":
    unittest.main()
