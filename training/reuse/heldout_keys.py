"""Score private output text after GPU timing and keep answer keys off the cluster."""
from __future__ import annotations

from collections import Counter
import json

from ..candidate_retention import sha_file
from .artifacts import digest
from .heldout import CAP, PROTOCOL, inventory
from .math_panel import number, score

# Only prompt files enter inference. Each of these digests binds a local scoring file.
KEYS = {
    "gsm8k-primary-references.jsonl": "aecdfd149bffde27fdc6ee66725f255cbad44792440dab62070063a4a75c8edf",
    "humaneval-primary-references.jsonl": "b6ab6553588a3d27f8dcb612a8b43c11b67966dd081ce59de525c54220166e5d",
}
PANEL = "4f19c91ee9c984cc89711d4888533575c40806c4c5dba8d9362b24a42e159e89"
RECEIPT = "245c901f98a020c13ebd3bc4a2b822ba2bd6ac56cb8bbe089d4a51c87b2b2b1d"


def read_keys(base):
    records = {}
    for name, sha in KEYS.items():
        file = base/name
        if sha_file(file) != sha:
            raise ValueError("Answer key changed")
        task = name.split("-")[0]
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if row["id"] in records:
                raise ValueError("Duplicate answer key")
            if task == "gsm8k":
                if number(str(row["answer"])) is None:
                    raise ValueError("Invalid math reference")
            elif not row["test"].strip() or not row["entryPoint"].isidentifier():
                raise ValueError("Invalid code test")
            records[row["id"]] = row
    return records


def selected(base, receipt):
    if sha_file(receipt) != RECEIPT:
        raise ValueError("Unexpected frozen prompt selection")
    selection = json.loads(receipt.read_text())["identity"]
    if (selection["protocol"] != PROTOCOL or selection["cap"] != CAP or selection["panel"] != PANEL
            or digest(selection["items"]) != PANEL):
        raise ValueError("Unexpected test protocol")
    prompts = inventory(base/"inputs")
    result = {}
    for item in selection["items"]:
        key = item["id"]
        r = prompts[key]
        if (digest(r.message) != item["content"] or r.task != item["task"] or r.group != item["group"]
                or r.reserve != item["reserve"] or key in result):
            raise ValueError("Changed held-out prompt")
        result[key] = r
    if Counter(r.task for r in result.values()) != {"gsm8k": 96, "humaneval": 48, "mt-bench": 48}:
        raise ValueError("Incomplete test panel")
    return result


def mark(request, text, stopped, keys, run=None):
    """Grade the first raw completion. A capped response remains in the denominator."""
    if not isinstance(text, str) or type(stopped) is not bool:
        raise ValueError("Expected text and a stop flag")
    if not stopped:
        return "capped"
    if request.task == "mt-bench":
        return "unjudged"
    key = keys[request.id]
    if request.task == "gsm8k":
        return score(text, str(key["answer"]), stopped)
    if request.task != "humaneval" or run is None:
        raise ValueError("Missing isolated HumanEval interpreter")
    # Preserve the model's indentation, fences and any extra prose verbatim.
    status = run(request.bare()+text, key["test"], key["entryPoint"])
    return "correct" if status == "pass" else "code_"+status
