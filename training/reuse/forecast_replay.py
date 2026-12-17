"""Counterfactual DSpine verification with a vocabulary frozen after the first draft.

The CPU replay takes indexed columns of dense scores to isolate selection.
The first draft uses Qwen states computed on the prompt alone. A separate
whole-answer control reproduces the older vocabulary protocol.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, digest, snapshot, source, target_model
from .best import reference
from .extension import visits
from .forecast_vocab import CORE, choose
from .fork import pack, progress_on_reference
from .grid import PASS_SHA, TableReader, label, transfer_rows
from .mtp_tree import Grid
from .narrow import ORDER_SHA, training_ids
from .paired import export
from .peers import catalog
from .pilot import append
from .rivals import RivalDraft, load_rival
from .rounding import platform
from .spine import transition_scores
from .train import DATA_SHA
from .trajectory import TRACE_SHA, references
from .vocabulary import top16

FULL = ("full", 0)
MODES = (("historical", 15), ("prompt", 15), ("prompt", 23))


class FrozenReader(TableReader):
    """Every rule shares the exact backbone state and transition parameters."""
    def __init__(self, bridge, order, prefix, *, historical=False, options=None):
        super().__init__(bridge)
        self.order, self.prefix = order, prefix
        self.historical, self.options = historical, options or {}
        self.lists, self.frames = None, {}

    def select(self, scores, stash, ids):
        if self.lists is None:
            if int(ids[0, 0]) != int(self.prefix[-1]):
                raise ValueError("The first draft must start with the confirmed anchor")
            if self.historical:
                self.lists = {("fixed", 32768): self.order[:32768].sort().values}
            else:
                self.lists = choose(self.order, self.prefix, scores, **self.options)
            self.frames = {key: [] for key in (FULL, *self.lists)}
        b = self.bridge
        first = not self.frames[FULL]
        memo = {}
        for key, kept in [(FULL, None), *self.lists.items()]:
            if kept is None or (first and key[0] != "fixed"):
                cand = memo[FULL][0] if FULL in memo else top16(scores)
            elif key[0] == "first":
                cand = memo["fixed", key[1]][0]
            else:
                cand = kept[top16(scores.index_select(-1, kept))]
            # Reuse the conditional table only after verifying the full list equality.
            item = next((x for x in memo.values() if torch.equal(cand, x[0])), None)
            if item is None:
                raw = transition_scores(stash, b.norm, cand, ids, b.head, b.tg, b.tsv, b.bias)
                z = (raw-raw.amax(-1, keepdim=True))/stash[1][1:, None, None].clamp_min(1e-6)
                if not torch.isfinite(z).all() or not torch.equal(raw.argmax(-1), z.argmax(-1)):
                    raise ValueError("Invalid conditional scores")
                item = cand, z
            memo[key] = item
            self.frames[key].append(item)
        cand, values = memo[FULL]
        return Grid(cand[None], values[None]).chain()


def advance(frames, answer):
    n = len(answer)-1
    if n < 1 or len(frames) != n:
        raise ValueError("Use exactly one table at every possible start")
    candidates, scores = (torch.stack(x) for x in zip(*frames, strict=True))
    truth = torch.stack([label(ids, answer[i+1:]) for i, ids in enumerate(candidates)])
    left = torch.arange(n, 0, -1)
    grid = Grid(candidates, scores)
    chain = grid.chain()
    targets = torch.tensor(answer[1:]+[-1]*candidates.size(1)).unfold(0, candidates.size(1), 1)[:n]
    hits = (chain == targets).long().cumprod(-1).sum(-1)
    paths = {"chain": torch.minimum(hits+1, left).tolist()}
    for key, tree in (("restricted", pack(scores, 31, alternatives=2, path_order=True)),
                      ("best", reference(scores.float().log_softmax(-1), 31))):
        paths[key] = progress_on_reference(tree, truth, left).tolist()
    return paths


def records(reader, answer, case, mode, depth):
    truth = torch.tensor(answer[1:])
    for (name, k), frames in reader.frames.items():
        values = advance(frames, answer)
        ids = reader.lists.get((name, k))
        missing = [] if ids is None else (~torch.isin(truth, ids)).nonzero().flatten().tolist()
        if name != "fixed":
            missing = [v for v in missing if v != 0]
        full = reader.frames[FULL]
        if name != "fixed" and any(not torch.equal(x, y) for x, y in zip(frames[0], full[0], strict=True)):
            raise ValueError("The full first pass changed")
        moved = sum(not torch.equal(f[0], g[0]) for f, g in zip(frames, full, strict=True))
        for rule, steps in values.items():
            route = visits(steps)
            if any(not 1 <= z <= min(depth+1, len(steps)-i) for i, z in enumerate(steps)):
                raise ValueError("Invalid forward progress")
            full_calls = len(route) if name == "full" else int(name != "fixed")
            counts = dict(case=case, protocol=mode, depth=depth, vocabulary=name, size=k, search=rule,
                          starts=len(steps), missing=len(missing), changed_lists=moved, calls=len(route),
                          full_calls=full_calls, projected_rows=full_calls*151936+(len(route)-full_calls)*k)
            yield counts, dict(**counts, advances=steps, unavailable=missing)


def replay(net, parts, prompt, answer, order, case, mode, depth):
    from transformers import DynamicCache
    if (mode, depth) not in MODES or not prompt or not 2 <= len(answer) <= 128:
        raise ValueError("Unknown comparison, empty prompt or invalid answer")
    model, bridge = parts
    prefix = torch.tensor([prompt+[answer[0]]])
    def taps(o):
        return torch.cat([o.hidden_states[i+1] for i in model.target_layer_ids], -1)
    reader = FrozenReader(bridge, order, prefix[0], historical=mode == "historical")
    draft = RivalDraft((model, reader), "dspine", "fresh", net, replay_depth=depth)
    cache = DynamicCache()
    pos = torch.arange(len(prompt)+128+32)[None]
    if mode == "historical":
        out = net.model(input_ids=torch.tensor([prompt+answer]), output_hidden_states=True, use_cache=False)
        state = taps(out)
    else:
        out = net.model(input_ids=prefix[:, :-1], output_hidden_states=True, use_cache=True)
        state = taps(out)
    draft.predict(prefix, len(prompt), state[:, :len(prompt)], cache, pos)
    if cache.get_seq_length() != len(prompt):
        raise ValueError("DSpine retained a future position")
    # Only now, after the first list has been frozen, supply subsequent tokens.
    if mode == "prompt" and len(answer) > 2:
        rest = net.model(input_ids=torch.tensor([answer[:-2]]), output_hidden_states=True,
                         past_key_values=out.past_key_values, use_cache=True)
        state = torch.cat((state, taps(rest)), dim=1)
        del rest
    del out
    tokens = torch.tensor([prompt+answer])
    for anchor in range(len(prompt)+1, tokens.size(1)-1):
        draft.predict(tokens[:, :anchor+1], anchor, state[:, anchor-1:anchor], cache, pos)
        if cache.get_seq_length() != anchor:
            raise ValueError("Wrong accepted context")
    yield from records(reader, answer, case, mode, depth)


@torch.inference_mode()
def run(args):
    source(args.root)
    path = snapshot(args.root)
    order = training_ids(args.root)
    net = target_model(path, device="cpu", disable_mmap=True)
    parts, revision = load_rival(args.root, "dspine", net, "cpu")
    if revision != catalog()["models"]["dspine"]["revision"] or torch.get_num_threads() != 16:
        raise ValueError("Changed DSpine or replay configuration")
    cases = list(transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128))
    if len(cases) != (20 if args.transfer else 10) or len({t for t, _, _ in cases}) != len(cases):
        raise ValueError("Incomplete recorded panel")
    args.out.mkdir(parents=True, exist_ok=False)
    result, trace = args.out/"counts.csv", args.out/"advances.jsonl"
    summary, samples = [], []
    with trace.open("x") as stream:
        for case, (_, prompt, answer) in enumerate(cases, 11 if args.transfer else 1):
            samples.append(digest([case, prompt, answer]))
            for mode, depth in MODES:
                for row, info in replay(net, parts, prompt, answer, order, case, mode, depth):
                    summary.append(row)
                    append(stream, info)
                print("VOCAB", case, mode, depth, len(summary), flush=True)
    result.write_text(export(summary))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               dspine=revision, panel=PANEL_SHA, training=DATA_SHA, order=ORDER_SHA, sizes=list(CORE),
               protocol=list(MODES), samples=samples, reference=PASS_SHA if args.transfer else TRACE_SHA,
               platform=platform(), counts=sha_file(result), advances=sha_file(trace)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("root", "out", "transfer"):
        parser.add_argument("--"+k, type=Path, required=k != "transfer")
    run(parser.parse_args())
