"""Read canonical target-regenerated turns without storing token arrays in RAM."""
from array import array
import hashlib
import json
from pathlib import Path
import re


def validate_turn(row, *, split, revision):
    if row["split"] != split:
        raise ValueError(f"Expected {split!r}, found {row['split']!r} in {row['id']}")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a pinned target commit")
    if row["target_revision"] != revision or row["tokenizer_revision"] != revision:
        raise ValueError(f"Teacher or tokenizer mismatch for {row['id']}")
    for field in ("id", "conversation_id", "group_id", "source"):
        if not isinstance(row[field], str) or not row[field]:
            raise ValueError(f"Invalid {field}")
    prefix, answer = row["prompt_ids"], row["completion_ids"]
    if not prefix or not answer or len(answer) > 4096 or len(prefix) + len(answer) > 8192:
        raise ValueError(f"Invalid token lengths for {row['id']}")
    for tokens in (prefix, answer):
        if not isinstance(tokens, list) or any(type(t) is not int or not 0 <= t < 151936 for t in tokens):
            raise ValueError(f"Invalid Qwen token IDs for {row['id']}")
    if row["assistant_loss_mask"] != [0] * len(prefix) + [1] * len(answer):
        raise ValueError(f"Assistant mask does not identify the current completion in {row['id']}")
    return row


class RegeneratedRows:
    """Index an immutable JSONL file by byte offset and verify its split and teacher."""

    def __init__(self, path, *, split, revision):
        self.path = Path(path)
        self.split = split
        self.revision = revision
        self.offsets = array("Q")
        self.groups = set()
        self.turns = 0
        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.short_completions = 0
        self.conversation_count = 0
        digest = hashlib.sha256()
        seen = set()
        conversations = set()
        with self.path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                row = validate_turn(json.loads(line), split=split, revision=revision)
                if row["id"] in seen:
                    raise ValueError(f"Duplicate turn id {row['id']}")
                seen.add(row["id"])
                conversations.add(row["conversation_id"])
                self.groups.add(row["group_id"])
                self.offsets.append(offset)
                self.turns += 1
                self.prompt_tokens += len(row["prompt_ids"])
                self.completion_tokens += len(row["completion_ids"])
                self.short_completions += len(row["completion_ids"]) < 2
                digest.update(line)
        if not self.offsets:
            raise ValueError(f"Empty {split} corpus")
        self.conversation_count = len(conversations)
        self.sha256 = digest.hexdigest()
        self.handle = self.path.open("rb")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        self.handle.seek(self.offsets[idx])
        return json.loads(self.handle.readline())

    def close(self):
        self.handle.close()
