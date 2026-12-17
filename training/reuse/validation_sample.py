"""Choose a disjoint diagnostic sample from the local Qwen conversation exports."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path

from ..completed_corpus import verify_lineage
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, panel, read
from .diagnostic import groups
from .train import check_data

PROTOCOL = "qwen-independent-prefixes-v1"
SIZE = 64
EXPECTED_ROWS = "ec2988e8a9092a5db84a28580dc03aead9bbf231ff0932124108e2e62c554c0f"
EXPECTED_INPUTS = "3931fd455a98abac0a6d8399c6ed752092ea5781ca3a3fc4b2e928cc0500b949"


def identity(row):
    return row["conversation_id"], row["group_id"], digest(row["prompt_ids"]), digest(row["completion_ids"])


def origin_index(manifest):
    """Bind each generated turn and conversation to a single original export."""
    source = {}
    shard_for = {}
    for number, entry in enumerate(manifest["generation_exports"]):
        file = Path(entry["directory"]) / "turns.jsonl"
        count = 0
        with file.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                cid = row["conversation_id"]
                if row["id"] in source or shard_for.setdefault(cid, number) != number:
                    raise ValueError("Repeated turn or conversation in different exports")
                source[row["id"]] = (number, identity(row))
                count += 1
        if count != entry["counts"].get("generated", 0):
            raise ValueError("Generation counts changed")
    return source


def verify_splits(training, validation, origin):
    """Allow an export to contribute different conversations to the two splits."""
    ids, conversations, families, prompts, shards = [], [], [], [], []
    for rows in (training, validation):
        turn, convo, group, prompt, shard = set(), set(), set(), set(), set()
        for i in range(len(rows)):
            row = rows[i]
            number, expected = origin[row["id"]]
            if expected != identity(row) or row["id"] in turn:
                raise ValueError("Changed or repeated original turn")
            turn.add(row["id"])
            convo.add(row["conversation_id"])
            group.add(row["group_id"])
            prompt.add(expected[2])
            shard.add(number)
        ids.append(turn)
        conversations.append(convo)
        families.append(group)
        prompts.append(prompt)
        shards.append(shard)
    if ids[0] & ids[1] or conversations[0] & conversations[1] or families[0] & families[1]:
        raise ValueError("A turn, conversation or group appears in both final splits")
    details = dict(exports=len({v[0] for v in origin.values()}), generated=len(origin),
                   turns=list(map(len, ids)), conversations=list(map(len, conversations)),
                   groups=list(map(len, families)), shards=list(map(len, shards)),
                   shared_exports=len(shards[0] & shards[1]),
                   shared_turns=0, shared_conversations=0, shared_groups=0,
                   shared_prompt_ids=len(prompts[0] & prompts[1]))
    return prompts[0], details


def choose(rows, prior_indices, forbidden, count=SIZE):
    """Draw distinct groups after removing training, earlier panels and duplicate inputs."""
    used = {rows[i]["group_id"] for i in prior_indices}
    blocked = set(forbidden)
    blocked.update(digest(rows[i]["prompt_ids"]) for i in prior_indices)
    candidates = []
    for i in range(len(rows)):
        r = rows[i]
        ids = r["prompt_ids"]
        if not 1 <= len(ids) <= 1024 or r["group_id"] in used or digest(ids) in blocked:
            continue
        # Sample groups uniformly, then choose one eligible turn within each group.
        def rank(value):
            return hashlib.sha256(f"{PROTOCOL}/{value}".encode()).digest()
        candidates.append((rank(r["group_id"]), rank(r["id"]), i))
    chosen = []
    for _, _, i in sorted(candidates):
        row = rows[i]
        key = digest(row["prompt_ids"])
        if row["group_id"] in used or key in blocked:
            continue
        used.add(row["group_id"])
        blocked.add(key)
        chosen.append(dict(index=i, group=digest(row["group_id"]), conversation=digest(row["conversation_id"]),
                           prompt=key, length=len(row["prompt_ids"]), source=row["source"]))
        if len(chosen) == count:
            return chosen
    raise ValueError("Insufficient distinct validation conversations")


def sample(root, snapshot):
    folder = root / "data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as training, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as val:
        check_data(folder, training, val)
        manifest = read(folder/"manifest.json")
        verify_lineage(folder, manifest)
        prior, audit = verify_splits(training, val, origin_index(manifest))
        warm, mixed = panel(snapshot, 30, 128, device="cpu")
        prior.update(digest(x[0].tolist()) for _, x in warm+mixed)
        selected = choose(val, [i for _, i in groups(val)], prior)
        contexts = [val[r["index"]]["prompt_ids"] for r in selected]
        if digest(selected) != EXPECTED_ROWS or digest(contexts) != EXPECTED_INPUTS:
            raise ValueError("The frozen 64 validation prompts changed")
        original = read(folder/"original-screen/manifest.json")["totals"]
        excluded = sum(v.get("excluded_turns", 0) for v in original.values())
        if audit["generated"] != sum(audit["turns"])+excluded:
            raise ValueError("Generated turns disagree with the original screen")
        audit["excluded_turns"] = excluded
    audit.update(sources=dict(Counter(r["source"] for r in selected)), protocol=PROTOCOL)
    return audit, selected, contexts
