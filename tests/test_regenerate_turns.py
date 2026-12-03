import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from training import regenerate_turns as gen
from training.corpus_speed import add_config, MASK


class Teacher:
    stop_ids = [1]

    def __init__(self):
        self.calls = []
        self.histories = []

    def encode(self, history):
        self.histories.append([m.copy() for m in history])
        if history[-1]["content"] == "too long":
            return [3] * 8192
        return list(" ".join(m["content"] for m in history).encode())

    def decode(self, ids):
        return "confirmed teacher answer"

    def generate(self, requests):
        self.calls.append([(r["row"]["id"], r["pos"], r["seed"]) for r in requests])
        return [(r["ids"], [7, 1], "stop", 1) for r in requests]


def row(cid, prompts, split="train"):
    turns = []
    for prompt in prompts:
        turns += [{"from": "human", "value": prompt}, {"from": "gpt", "value": "secret original answer"}]
    return dict(id=cid, conversation_id=cid, group_id="g-" + cid, source="synthetic", split=split,
                original_conversations=turns)


class RegenerationTest(unittest.TestCase):
    def test_restart_replays_actual_teacher_history_and_keeps_shards_disjoint(self):
        teacher = Teacher()
        rows = [row("a", ["first", "second"]), row("b", ["other"]), row("c", ["too long", "never reached"])]
        rows.append(dict(id="d", conversation_id="d", group_id="d", source="synthetic", split="train",
                         original_conversations=[{"from": "human", "value": "unanswered"}]))
        identity = dict(split="train", revision="pinned", start_index=0, stop_index=None, shard_index=0, num_shards=1,
                        batch_size=16)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "sample.jsonl"
            src.write_text("".join(json.dumps(v) + "\n" for v in rows))
            with sqlite3.connect(root / "db") as db:
                gen.bind(db, identity)
                self.assertFalse(gen.run_rows(db, src, teacher, identity, lambda: bool(teacher.calls)))
                self.assertEqual(len(teacher.calls), 1)
            with sqlite3.connect(root / "db") as db:
                with self.assertRaises(ValueError):
                    gen.bind(db, {**identity, "revision": "changed"})
                gen.bind(db, identity)
                self.assertTrue(gen.run_rows(db, src, teacher, identity, lambda: False))
                snapshot = gen.publish(db, root / "export", identity)
                self.assertEqual(snapshot["counts"], {"generated": 3, "skipped": 3})
                self.assertEqual(snapshot, gen.publish(db, root / "export", identity))
                self.assertEqual(len(teacher.calls), 2)
                records = [json.loads(v) for v in (root / "export/turns.jsonl").read_text().splitlines()]
                self.assertEqual([(v["conversation_id"], v["turn_index"]) for v in records], [("a", 1), ("a", 3), ("b", 1)])
                self.assertEqual(bytes(records[1]["prompt_ids"]).decode(), "first confirmed teacher answer second")
                for v in records:
                    self.assertEqual(v["assistant_loss_mask"], [0] * len(v["prompt_ids"]) + [1, 1])
                    self.assertEqual(v["completion_ids"], [7, 1])
                    self.assertEqual(v["seed"], gen.seed_for(v["conversation_id"], v["turn_index"]))
                    self.assertNotIn("secret original", bytes(v["prompt_ids"]).decode())
                (root / "export/turns.jsonl").write_text("tamper")
                with self.assertRaises(ValueError):
                    gen.publish(db, root / "export", identity)
            shards = []
            for idx in (0, 1):
                sharded = {**identity, "shard_index": idx, "num_shards": 2}
                with sqlite3.connect(":memory:") as db:
                    gen.bind(db, sharded)
                    gen.run_rows(db, src, Teacher(), sharded, lambda: False)
                    shards.append({r[0] for r in db.execute("SELECT conversation FROM finished")})
            self.assertFalse(shards[0] & shards[1])
            self.assertEqual(shards[0] | shards[1], {"a", "b", "c", "d"})

    def test_final_generation_rejects_provisional_and_changed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "train-full.jsonl"
            f.write_text("sample")
            m = Path(tmp) / "manifest.json"
            m.write_text(json.dumps({"files": {f.name: gen.sha_file(f)}, "coverage_status": "provisional",
                                     "evaluation_coverage": []}))
            for stage in ("pilot", "development", "final"):
                with self.assertRaises(ValueError):
                    gen.verify_corpus(f, m, stage, "train")

    def test_speed_rejects_unresolved_and_misaligned_rows(self):
        class Captured:
            def __init__(self):
                self.texts = []
            def add(self, text, witness):
                self.texts.append((text, witness))
        idx = Captured()
        original = dict(question_id="q1", src_id="17", source="official", category="math", turns=[MASK])
        hydrated = {**original, "messages": [{"role": "user", "content": "actual prompt"}]}
        for invalid in ({**hydrated, "src_id": "other"},
                        {**hydrated, "messages": [{"role": "user", "content": MASK}]}):
            with self.assertRaises(ValueError):
                add_config(idx, "qualitative", [original], [invalid])
        verified = add_config(idx, "qualitative", [original], [hydrated])
        self.assertEqual(verified["original_masked_rows"], 1)
        self.assertEqual(idx.texts, [("actual prompt", "SPEED/qualitative/q1/0")])


if __name__ == "__main__":
    unittest.main()
