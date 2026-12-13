"""Exercise shared-dataset checks on small, local Parquet shards."""
from pathlib import Path
import tempfile
import unittest

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None

from training.corpus_sources import sha_file
from training.reuse import shared_rows as shared


@unittest.skipIf(pa is None, "Requires PyArrow to create synthetic training shards")
class SharedRowsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = dict(format=shared.FORMAT, max_length=3072, tokenizer_revision="f" * 40,
                             train_replies=0, files={})

    def add(self, uid, prompt, **changes):
        row = dict(id=uid, conversation_id="conversation", group_id="group", source="example",
                   turn_index=1, origin="public", origin_row=0, origin_shard="archive.parquet",
                   prompt_ids=prompt, completion_ids=[21, 22])
        row.update(changes)
        columns = {key: pa.array([value], type=pa.list_(pa.int32()) if key in shared.TOKENS else None)
                   for key, value in row.items()}
        path = self.root / f"{self.manifest['train_replies']}.parquet"
        pq.write_table(pa.table(columns), path)
        self.manifest["files"][path.name] = dict(sha256=sha_file(path), replies=1)
        self.manifest["train_replies"] += 1
        return path

    def test_multiple_replies_can_share_conversation_and_group(self):
        self.add("first", [1, 2])
        self.add("second", [1, 2, 21, 22, 3], turn_index=2)
        self.assertEqual(shared.verify(self.root, self.manifest),
                         dict(train_replies=2, shards=2, prompt_tokens=7, completion_tokens=4))
        first, second = shared.iter_replies(self.root, self.manifest)
        self.assertEqual(first["assistant_loss_mask"], [0, 0, 1, 1])
        self.assertEqual(second["assistant_loss_mask"], [0] * 5 + [1, 1])
        self.assertEqual(second["tokenizer_revision"], "f" * 40)
        self.assertNotIn("target_revision", first)
        self.assertEqual(first["origin"], "public")

    def test_checksum_of_later_shard_precedes_first_reply(self):
        self.add("first", [1])
        second = self.add("second", [2])
        second.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            next(shared.iter_replies(self.root, self.manifest))

    def test_duplicate_across_shards(self):
        self.add("first", [1])
        for uid, prompt, reason in (("first", [2], "ID"), ("second", [1], "prompt")):
            with self.subTest(reason=reason):
                path = self.add(uid, prompt)
                with self.assertRaisesRegex(ValueError, reason):
                    shared.verify(self.root, self.manifest)
                del self.manifest["files"][path.name]
                self.manifest["train_replies"] -= 1

    def test_manifest_and_shard_counts(self):
        path = self.add("first", [1])
        self.manifest["train_replies"] = 2
        with self.assertRaisesRegex(ValueError, "counts"):
            shared.verify(self.root, self.manifest)
        self.manifest["files"][path.name]["replies"] = 2
        with self.assertRaisesRegex(ValueError, "count changed"):
            shared.verify(self.root, self.manifest)

    def test_invalid_values(self):
        for changes in (dict(origin=""), dict(origin_row=-1), dict(turn_index=0),
                        dict(completion_ids=[]), dict(completion_ids=[151936]),
                        dict(completion_ids=[-1]), dict(completion_ids=[None]),
                        dict(completion_ids=[5] * 3072)):
            with self.subTest(case=next(iter(changes))):
                self.manifest.update(train_replies=0, files={})
                self.add("first", [1], **changes)
                with self.assertRaises(ValueError):
                    shared.verify(self.root, self.manifest)
