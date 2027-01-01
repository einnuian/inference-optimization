"""Calculate minimum verification calls for fixed answers at each draft depth."""
from __future__ import annotations

import argparse
import heapq
from pathlib import Path


def minimum(lengths, depth, width=4):
    """Count one initial output, then at most depth proposals plus one target token.

    Each request occupies one slot throughout its response. When a slot opens,
    the next request in the queue can use it at the start of the next round.
    The release time of each slot is a round index, so prefill consumes no
    rounds. Length-one responses can finish immediately in the same slot.
    """
    if (type(depth) is not int or depth < 0 or type(width) is not int or width < 1
            or not lengths or len(lengths) % width
            or any(type(n) is not int or n < 1 for n in lengths)):
        raise ValueError("Supply complete groups of positive response lengths and a nonnegative depth")
    work = [(n-1+depth)//(depth+1) for n in lengths]
    # The kth largest count is the number of rounds with at least k live owners.
    at_least = [0]*width
    for start in range(0, len(lengths), width):
        group = sorted(work[start:start+width], reverse=True)
        at_least = [a+b for a, b in zip(at_least, group, strict=True)]

    def fill(wave):
        free = [0]*width
        for n in wave:
            heapq.heapreplace(free, free[0]+n)
        return max(free)

    return dict(depth=depth, tokens=sum(lengths), requests=len(lengths), slots=width,
                visits=sum(work), fixed=at_least[0],
                **{f"at_least_{k}": v for k, v in enumerate(at_least, 1)},
                forward=fill(work), reverse=fill(reversed(work)),
                any_order_floor=max(max(work), (sum(work)+width-1)//width))


def identical(studies):
    """Require identical request tokens, stopping rules and outputs across jobs."""
    if len(studies) < 2:
        raise ValueError("A cross-study comparison needs two or more measurements")
    reference = None
    for data, rows in studies:
        config = {k: data[k] for k in ("inputs", "count", "cap", "eos", "labels")}
        answers = {}
        n = data["count"]
        if (len(config["inputs"]) != n or len(set(config["labels"])) != n
                or len(config["labels"]) != n or len({tuple(x) for x in config["inputs"]}) != n):
            raise ValueError("Incomplete or duplicate inputs")
        for row in rows:
            if len(set(row["indices"])) != len(row["indices"]):
                raise ValueError("Duplicate answer in one timed group")
            for i, ids in zip(row["indices"], row["ids"], strict=True):
                if (type(i) is not int or not isinstance(ids, list) or not 1 <= len(ids) <= data["cap"]
                        or any(type(x) is not int or x < 0 for x in ids)
                        or any(x in data["eos"] for x in ids[:-1])
                        or len(ids) < data["cap"] and ids[-1] not in data["eos"]
                        or answers.setdefault(i, ids) != ids):
                    raise ValueError("Missing stop or inconsistent controlled tokens")
        if set(answers) != set(range(n)):
            raise ValueError("Missing or unregistered response")
        pair = config, [answers[i] for i in range(n)]
        if reference is not None and reference != pair:
            raise ValueError("Changed prompts, stopping rules or reference responses")
        reference = pair
    return [len(x) for x in reference[1]]


def load(folder):
    """Read an already verified controlled run and check its receipt and content digests."""
    from .artifacts import TARGET, digest, read
    from .packet_joint import unpack
    data = read(folder/"requests.json")
    info, rows, _ = unpack(folder, digest(data))
    root = folder.parent if folder.name == "controlled" else folder
    if info["release"] != root.parent.name or info["target"] != TARGET:
        raise ValueError("Changed source or Qwen weights")
    if folder.name == "controlled":
        from ..candidate_retention import sha_file
        receipt = read(root/"complete.json")
        if (sha_file(folder/"complete.json") not in receipt["children"]
                or receipt["plan"] != digest(data)
                or any(info[k] != v for k, v in receipt["identity"].items())):
            raise ValueError("Controlled run differs from the enclosing experiment")
    return data, rows


def main():
    from .paired import export
    p = argparse.ArgumentParser()
    p.add_argument("controlled", type=Path, nargs="+")
    args = p.parse_args()
    lengths = identical([load(folder) for folder in args.controlled])
    print(export([minimum(lengths, d) for d in (0, 3, 7, 11, 15, 19, 23, 27, 31)]), end="")


if __name__ == "__main__":
    main()
