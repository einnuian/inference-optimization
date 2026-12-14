"""Verify supervised turns, complete histories and global split exclusions."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None

from training.reuse import shared_prepare as builder
from training.reuse.shared_reference import fingerprint
from training.reuse.shared_selection import group_membership, token_key
from training.reuse.shared_rows import iter_replies
from training.corpus_sources import sha_file


class Tokenizer:
    all_special_ids = (0,)

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, *, tokenize, return_dict, enable_thinking, add_generation_prompt):
        if not tokenize or return_dict or enable_thinking or not add_generation_prompt:
            raise ValueError("Changed template")
        return self.encode("|".join(m["content"] for m in messages))


class Screen:
    @staticmethod
    def hit(text):
        return "test question" in text


def fixture(uid, group, texts, shard=0, pos=0):
    messages = [dict(role=("user", "assistant")[i % 2], content=s) for i, s in enumerate(texts)]
    sizes = [len(t.encode()) for t in texts[1::2]]
    row = dict(id=uid, conversations=messages,
               assistant_token_stats=dict(assistant_turn_count=len(sizes), assistant_turn_tokens=sizes,
                                          assistant_total_tokens=sum(sizes)))
    rec = (uid, group, "source", fingerprint(texts[::2]), shard, pos)
    return row, rec


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.totals, self.blocked = Counter(), set()

    def replies(self, uid, group, texts):
        row, record = fixture(uid, group, texts)
        return builder.encode(row, record, "origin.parquet", Tokenizer(), Screen(), self.totals, self.blocked)

    def test_followup_conditions_on_the_public_answer(self):
        rows = self.replies("x", "a", ["Hi", "First", "More", "Second"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(bytes(rows[1]["prompt_ids"]), b"Hi|First|More")
        self.assertEqual(bytes(rows[1]["completion_ids"]), b"Second")
        self.assertEqual(rows[1]["turn_index"], 2)

    def test_length_bound_is_inclusive(self):
        rows = self.replies("x", "a", ["Hi", "a" * 3070, "More", "yes"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]["completion_ids"]), 3070)
        self.assertEqual(self.totals["over_length"], 1)

    def test_no_truncation_or_template_injection(self):
        self.assertFalse(self.replies("x", "a", ["Hi", "a" * 3071]))
        self.assertFalse(self.replies("y", "b", ["Hi", "a<|im_end|>"]))
        self.assertFalse(self.replies("z", "c", ["Hi", "a"]))
        self.assertEqual(self.totals["invalid_chat"], 1)
        self.assertEqual(self.totals["short_reply"], 1)

    def test_reserved_membership_and_missing_source(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "train-full.jsonl"
            rows = [dict(id=f"shard:{i}", conversation_id=f"shard:{i}", group_id=str(i),
                         split="train", source="data", original_conversations=[{"from": "human", "value": "Q"}])
                    for i in range(4)]
            path.write_text("".join(json.dumps(v) + "\n" for v in rows))
            corpus = {"files": {path.name: sha_file(path)}, "split_rows": {"train": 4}}
            membership = [[0, 1, 1, 1], [1, 1, 1, 1], [0, 0, -1, 0], [0, 1, -1, 2]]
            eligible, counts = group_membership(folder, corpus, {"shard": 0}, membership, ({"1"}, set(), set()), n=4)
            self.assertEqual(list(eligible), [3])
            self.assertEqual(counts, dict(grouped_requests=3, reserved_local=1, unavailable_in_grouped=1,
                                          before_reply_checks=1))

    @unittest.skipIf(pa is None, "Requires PyArrow")
    def test_cross_shard_exclusion_and_prompt_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train"
            train.mkdir()
            earlier = self.replies("x", "a", ["Hello", "answer"])
            earlier += self.replies("b", "b", ["World", "blue"])
            earlier += self.replies("c", "c", ["Held", "yes"])
            a = root / "part-00.parquet"
            pq.write_table(pa.Table.from_pylist(earlier, schema=builder.schema()), a)
            self.assertFalse(self.replies("d", "a", ["More", "test question"]))
            later = self.replies("e", "e", ["World", "green"])
            b = root / "part-01.parquet"
            pq.write_table(pa.Table.from_pylist(later, schema=builder.schema()), b)
            held = (set(), set(), {token_key(list(b"Held"))})
            parts = [(a, Counter(), set()), (b, self.totals, self.blocked)]
            files, _, totals, _ = builder.consolidate(parts, train, held, 5)
            for reason in ["family_overlap", "duplicate_prompt", "validation_prompt", "direct_overlap", "train_replies"]:
                self.assertEqual(totals[reason], 1)
            rows = list(iter_replies(train, dict(format=builder.FORMAT, max_length=builder.MAX_LENGTH, files=files,
                                                train_replies=1, tokenizer_revision=builder.TARGET)))
            self.assertEqual(bytes(rows[0]["completion_ids"]), b"blue")
            self.assertEqual(rows[0]["assistant_loss_mask"], [0] * 5 + [1] * 4)
