"""Verify the reference split and public reply mapping with local Parquet fixtures."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None

from training.corpus_sources import sha_file
from training.reuse import reply_scale as scale, shared_reference as ref


def questions(idx):
    return [f"Prompt {idx}", f"Follow-up {idx}\n"] if idx in (0, 1, 7) else [f"Prompt {idx}"]


def original(idx):
    turns = []
    for q in questions(idx):
        turns.extend([{"from": "human", "value": q}, {"from": "gpt", "value": "Original"}])
    return {"conversations": turns}


def regenerated(idx):
    turns = []
    for q in questions(idx):
        turns.extend([dict(role="user", content=q), dict(role="assistant", content="Reply")])
    n = len(questions(idx))
    stats = dict(assistant_turn_tokens=[1] * n, assistant_turn_count=n, assistant_total_tokens=n)
    return dict(id=idx, conversations=turns, assistant_token_stats=stats)


@unittest.skipIf(pa is None, "Requires NumPy and PyArrow for the local source fixtures")
class ReferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scratch = self.root / "scratch"
        self.output = self.root / "reference"
        self.dropped = self.root / "dropped_ids.jsonl"
        self.pin = self.root / "public_sampled.json"
        self.use(redirect_stdout(io.StringIO()))

    def use(self, context):
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def fixture(self, public, extra_missing=False):
        # Keep the upstream exclusion count of 863 and supply three available records.
        raw = self.root / "data/raw/open-perfectblend/data"
        raw.mkdir(parents=True)
        hashes = []
        for i in range(6):
            path = raw / f"train-{i:05d}-of-00006.parquet"
            rows = [original(j) for j in range(i * 145, min(866, (i + 1) * 145))]
            pq.write_table(pa.Table.from_pylist(rows), path)
            hashes.append(sha_file(path))
        for module in (ref, scale):
            self.use(patch.multiple(module, EXPECTED_ROWS=866, SHARDS=hashes))

        present = {0, 7, 864 if extra_missing else 865}
        self.dropped.write_text("".join(
            json.dumps(dict(id=j, reason="length" if j == 1 else "other")) + "\n"
            for j in range(866) if j not in present))
        pins = dict(id="test/local", revision="a" * 40, files={})
        for i, rows in enumerate((public[:2], public[2:])):
            name = f"data/part-{i}.parquet"
            path = self.root / name
            pq.write_table(pa.Table.from_pylist(rows), path)
            pins["files"][name] = dict(size=path.stat().st_size, sha256=sha_file(path))
        self.pin.write_text(json.dumps(pins))
        self.use(patch.multiple(ref, PIN=self.pin, PUBLIC_REPLIES=5, DROPPED=sha_file(self.dropped)))
        self.use(patch.object(scale, "__file__", str(self.root / "reply_scale.py")))

        def download(repo, name, **kwargs):
            self.assertEqual(repo, pins["id"])
            self.assertEqual(kwargs, dict(revision=pins["revision"], repo_type="dataset",
                                          cache_dir=self.scratch / "cache", token=False))
            return self.root / name

        self.use(patch.dict(sys.modules, huggingface_hub=SimpleNamespace(hf_hub_download=download)))
        with patch.object(sys, "argv", ["reply_scale", "--root", str(self.root), "--out", str(self.scratch)]):
            scale.main()

    def test_seed_and_rounded_up_holdout(self):
        # The first two entries of the seed-42 permutation of 21 records are 16 and 10.
        self.assertEqual(np.flatnonzero(~scale.training_mask(21)).tolist(), [10, 16])

    def test_reordered_public_rows_and_missing_multiturn_replies(self):
        self.fixture([regenerated(i) for i in (7, 865, 0)])
        ref.prepare(self.root, self.root)
        manifest = ref.read(self.output / "manifest.json")
        source = manifest["scale"]
        self.assertEqual(source["train_rows"], 822)
        self.assertEqual(source["total_reply_requests"], 869)
        self.assertEqual(source["eval_reply_requests"], 45)
        self.assertEqual(source["train_reply_requests"], 824)
        self.assertEqual(manifest["reference_training_replies"], 3)
        self.assertEqual(manifest["missing_training_replies"], {"length": 2, "other": 819})
        self.assertEqual(manifest["dropped_sha256"], sha_file(self.dropped))
        index = self.output / "membership.parquet"
        self.assertEqual(manifest["membership_sha256"], sha_file(index))
        rows = pq.read_table(index).to_pylist()
        self.assertEqual(len(rows), 866)
        for idx, train, shard, offset in [(0, True, 1, 0), (1, True, -1, -1),
                                          (7, False, 0, 0), (865, True, 0, 1)]:
            self.assertEqual(rows[idx], dict(source_id=idx, train=train, replies=len(questions(idx)),
                                             public_shard=shard, public_row=offset))

    def test_swapped_user_messages(self):
        public = [regenerated(i) for i in (7, 865, 0)]
        messages = public[-1]["conversations"]
        messages[0], messages[2] = messages[2], messages[0]
        self.fixture(public)
        with self.assertRaisesRegex(ValueError, "user messages disagree"):
            ref.prepare(self.root, self.root)
        self.assertFalse(self.output.exists())

    def test_duplicate_id_across_public_shards(self):
        self.fixture([regenerated(i) for i in (7, 865, 7)])
        with self.assertRaisesRegex(ValueError, "repeated ID"):
            ref.prepare(self.root, self.root)
        self.assertFalse(self.output.exists())

    def test_missing_ids_must_match_exclusions(self):
        self.fixture([regenerated(i) for i in (7, 865, 0)], extra_missing=True)
        with self.assertRaisesRegex(ValueError, "Missing IDs"):
            ref.prepare(self.root, self.root)
        self.assertFalse(self.output.exists())

    def test_changed_exclusion_checksum(self):
        self.fixture([regenerated(i) for i in (7, 865, 0)])
        self.dropped.write_text("")
        with self.assertRaisesRegex(ValueError, "exclusions changed"):
            ref.prepare(self.root, self.root)
        self.assertFalse(self.output.exists())
