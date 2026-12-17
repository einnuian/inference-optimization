import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training import plan_training_exposure
from training.regenerated_rows import RegeneratedRows
from training.train_reserve import TrainingRows
from training.training_eligibility import EligibleTrainingTurns


REVISION = "a" * 40


def turn(rid, conversation, length, split="train"):
    return dict(id=rid, conversation_id=conversation, group_id=conversation, source="unit", split=split,
                prompt_ids=[10], completion_ids=[12] * length, assistant_loss_mask=[0] + [1] * length,
                target_revision=REVISION, tokenizer_revision=REVISION)


class EligibilityTests(unittest.TestCase):
    def test_shared_study_order_and_planner_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train.jsonl"
            rows = [turn("short", "only-short", 1), turn("a\nα", "multi", 2),
                    turn("short-2", "multi", 1), turn('b"c', "multi", 3), turn("tail", "last", 2)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            snap = root / "teacher-snapshot.json"
            snap.write_text(json.dumps({"revision": REVISION}))
            source = TrainingRows(path, REVISION, 42)
            self.addCleanup(source.close)
            eligible = EligibleTrainingTurns(source)
            self.assertEqual([eligible[i]["id"] for i in range(len(eligible))], ["a\nα", 'b"c', "tail"])
            expected_digest = hashlib.sha256('"a\\nα"\n"b\\"c"\n"tail"\n'.encode()).hexdigest()
            self.assertEqual(eligible.receipt["ordered_eligible_ids_sha256"], expected_digest)
            self.assertEqual(eligible.receipt["skipped_one_token_turns"], 2)
            self.assertEqual(eligible.receipt["source_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            # Qualification still sees one-token rows. Study shuffling covers the eligible view each epoch.
            self.assertEqual({source.row_for(i)["id"] for i in range(len(source))}, {r["id"] for r in rows})
            source.training_indices = eligible.indices
            source.epoch = None
            for start in (0, 3):
                self.assertEqual({source.row_for(i)["id"] for i in range(start, start + 3)}, {"a\nα", 'b"c', "tail"})
            argv = ["planner", "--rows", str(path), "--teacher-snapshot", str(snap), "--global-batch", "2",
                    "--passes", "3", "--warmup-passes", "1", "--refresh-anchors", "32"]
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
                plan_training_exposure.main()
            result = json.loads(out.getvalue())
            self.assertEqual(result["training_eligibility"], eligible.receipt)
            self.assertEqual(result["optimizer_steps_each_method"], 3)
            self.assertEqual(result["native_omitted_per_shuffled_epoch"], 1)
            self.assertEqual(result["b_max_supervised_rows_per_warmup_turn"], 224)
            self.assertEqual(result["conversations"], 2)
            self.assertEqual(result["source_conversations"], 3)

    def test_changed_source_empty_view_and_nontraining_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            for split, count in (("train", 1), ("validation_selection", 2), ("train", 3)):
                path.write_text(json.dumps(turn("x", "x", count, split)) + "\n")
                raw = RegeneratedRows(path, split=split, revision=REVISION)
                try:
                    if count == 3:
                        path.write_text(json.dumps(turn("y", "x", 3)) + "\n")
                    with self.assertRaises(ValueError):
                        EligibleTrainingTurns(raw)
                finally:
                    raw.close()


if __name__ == "__main__":
    unittest.main()
