import json
import signal
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import build_data_units as builder
from training import data_stages as stages


INITIAL = {"id": "010-generate-qualification-v2", "reviewer": "gpt-6.2-astra", "review_status": "passed"}


class DataStageTests(unittest.TestCase):
    def test_graph_covers_every_conversation_once_and_prioritizes_pilot(self):
        root = Path("/cluster/run")
        units = list(builder.graph(root, "e" * 40, INITIAL))
        produced = set()
        intervals = {}
        for unit in units:
            self.assertTrue(set(unit["requires_units"]) <= produced | {"@initial"})
            self.assertNotIn(unit["id"], produced)
            produced.add(unit["id"])
            command = unit["argv"]
            if unit["lane"] != "gpu":
                continue
            value = lambda flag: command[command.index(flag) + 1]
            split = value("--split")
            intervals.setdefault(split, []).append(
                (int(value("--start-index")), int(value("--stop-index")))
            )
            self.assertTrue(value("--input").endswith(".jsonl"))
            self.assertEqual(value("--batch-size"), "16")
            self.assertEqual(command[2], "training.regenerate_turns")
            self.assertEqual(unit["produces"][0]["fields"]["identity.revision"], stages.TEACHER)
        self.assertEqual(set(intervals), {"train", "validation_selection", "validation_calibration"})
        intervals["train"].append((0, 8))
        for split, size in (
            ("train", 791672),
            ("validation_selection", 21992),
            ("validation_calibration", 21992),
        ):
            rows = sorted(intervals[split])
            self.assertEqual(rows[0][0], 0)
            self.assertEqual(rows[-1][1], size)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(rows, rows[1:])))
        for rung, pr in (("10k", 20), ("100k", 70), ("full", 80)):
            self.assertTrue(all(u["priority"] == pr for u in units if u["id"].startswith(f"data-{rung}-")))
        self.assertNotIn("test", intervals)
        self.assertIn(
            "data-10k-screen-eeeeeeee",
            next(u for u in units if u["id"] == "data-100k-screen-eeeeeeee")["requires_units"],
        )

    def test_independent_audit_rejects_wrong_interval_even_for_a_valid_stop_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data/generation-v1/10k/train/0000008-0000010"
            folder.mkdir(parents=True)
            m = folder / "manifest.json"
            identity = dict(
                stage="pilot",
                split="train",
                start_index=8,
                stop_index=10,
                batch_size=16,
                shard_index=0,
                num_shards=1,
                corpus_manifest_sha256=stages.CORPUS_SHA,
                source_sha256="f" * 64,
                coverage_status="registered-native-protocol",
            )
            fake = folder.with_name(folder.name + "-generation-audit.json")
            fake.write_text('{"status":"passed"}')
            inventory = {"files": {"train-10k.jsonl": "f" * 64}}
            args = [("train", 8, 10, folder)]
            with (
                patch.object(stages, "verify_corpus", return_value=inventory),
                patch.object(stages, "exports_for_rung", return_value=args),
                patch.object(stages.audit_generation, "publish", return_value=fake),
            ):
                for change, actual, success in (
                    ({}, 2, True),
                    ({"start_index": 9}, 2, False),
                    ({}, 1, False),
                    ({"source_sha256": "0" * 64}, 2, False),
                    ({"batch_size": 1}, 2, False),
                ):
                    m.write_text(json.dumps(dict(identity={**identity, **change}, conversations=actual)))
                    if success:
                        stages.check_exports(root, "10k", 2)
                        r = stages.read_json(root / "data/generation-v1/10k-audit.json")
                        self.assertEqual(
                            r["checked_exports"][0]["manifest_sha256"], stages.corpus_sources.sha_file(m)
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "registered source interval"):
                            stages.check_exports(root, "10k", 2)

    def test_recovered_screen_requires_original_hashes_registered_source_and_exact_predecessor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "100k"
            out.mkdir()
            old = root / "10k"
            old.mkdir()
            (old / "manifest.json").write_text('{"x":1}')
            data = {"train.jsonl": b"one\n", "validation-selection.jsonl": b"two\n"}
            for name, val in data.items():
                (out / name).write_bytes(val)
            record = dict(
                rung="100k",
                splits=["train", "validation_selection"],
                core={
                    "target_revision": stages.TEACHER,
                    "corpus_manifest_sha256": stages.CORPUS_SHA,
                    "screening_script_sha256": "d6fa606e128e07f05df25520fc35a5ea8f368adf82d4443fcfedafa6f9647206",
                    "generation_policy": {"script_sha256": stages.audit_generation.GENERATOR_SHA256},
                },
                coverage_status="registered-native-protocol",
                previous_manifest_sha256=stages.corpus_sources.sha_file(old / "manifest.json"),
                generation_exports=[{"manifest_sha256": "old-sha"}, {"manifest_sha256": "new-sha"}],
                files={name: stages.corpus_sources.sha_file(out / name) for name in data},
            )
            (out / "manifest.json").write_text(json.dumps(record))
            args = (out, "100k", ["train", "validation_selection"], ["new-sha", "old-sha"], old)
            self.assertEqual(stages.verify_screen(*args), record)
            with self.assertRaises(ValueError):
                stages.verify_screen(*args[:-1], None)
            (out / "train.jsonl").write_bytes(b"two\n")
            with self.assertRaisesRegex(ValueError, "integrity"):
                stages.verify_screen(*args)

    def test_allocation_warning_unwinds_cpu_screen_scratch(self):
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            with self.assertRaises(SystemExit) as caught:
                with tempfile.TemporaryDirectory() as scratch:
                    path = Path(scratch)
                    stages.interrupt(sig, None)
            self.assertEqual(caught.exception.code, 75)
            self.assertFalse(path.exists())

    def test_reviewed_descriptor_hash_is_immutable(self):
        ref = builder.approved_ref(INITIAL)
        changed = {**INITIAL, "requires_files": [{"path": "other.json"}]}
        self.assertNotEqual(builder.approved_ref(changed), ref)
        self.assertEqual(
            builder.approved_ref({**INITIAL, "review_status": "candidate", "reviewer": None}), ref
        )


if __name__ == "__main__":
    unittest.main()
