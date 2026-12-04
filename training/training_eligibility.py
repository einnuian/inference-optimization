"""Index shared training turns that give every matched method an assistant transition."""
from array import array
import hashlib
import json


class EligibleTrainingTurns:
    """Retain verified source order and IDs while indexing only eligible training turns."""

    def __init__(self, source):
        if source.split != "train":
            raise ValueError("Training eligibility applies only to the training split")
        self.source = source
        self.indices = array("Q")
        eligible_ids = hashlib.sha256()
        source_bytes = hashlib.sha256()
        conversations = set()
        prompt_tokens = completion_tokens = 0
        # Sequential scan avoids a second in-memory copy of the source token arrays.
        with source.path.open("rb") as handle:
            for index, line in enumerate(handle):
                source_bytes.update(line)
                row = json.loads(line)
                if len(row["completion_ids"]) < 2:
                    continue
                self.indices.append(index)
                # One UTF-8 JSON string per line preserves boundaries for arbitrary IDs.
                encoded_id = json.dumps(row["id"], ensure_ascii=False).encode("utf-8")
                eligible_ids.update(encoded_id + b"\n")
                conversations.add(row["conversation_id"])
                prompt_tokens += len(row["prompt_ids"])
                completion_tokens += len(row["completion_ids"])
        if source_bytes.hexdigest() != source.sha256:
            raise ValueError("The training source changed during eligibility indexing")
        if not self.indices:
            raise ValueError("No training turn has two or more completion tokens")
        self.receipt = dict(rule="completion_token_count >= 2", source_sha256=source.sha256,
                            source_turns=len(source), eligible_turns=len(self.indices),
                            skipped_one_token_turns=len(source) - len(self.indices),
                            ordered_eligible_ids_sha256=eligible_ids.hexdigest(),
                            id_encoding="newline-terminated UTF-8 JSON strings in source order",
                            eligible_conversations=len(conversations), eligible_prefix_tokens=prompt_tokens,
                            eligible_completion_tokens=completion_tokens)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.source[self.indices[index]]
