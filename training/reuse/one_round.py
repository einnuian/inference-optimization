"""How many rows of the last verification does the next proposal need?

Both drafters start at exactly the positions their earlier proposals reach.
A CPU replay reconstructs the prior verifier outputs once for each distinct
rejected suffix. No future reference token enters the shortlist.
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, resolve, snapshot, source, target_model
from .extension import scores
from .grid import PASS_SHA, TableReader, transfer_rows
from .narrow import ID_STUDY, SINGLE_IDS, ORDER_SHA, training_ids
from .offpath import CAPS, chain, reconstruct
from .paired import export
from .pilot import load_model
from .rivals import RivalDraft, load_rival
from .spine import select_reference
from .trajectory import TRACE_SHA, progress, references
from .vocabulary import CONTEXT, WINDOW, top16

# (number of candidates per score vector, include rejected rows, keep 32 committed rows)
MODES = {
    "path16": (16, False, False),
    "round1": (1, True, False),
    "round4": (4, True, False),
    "round16": (16, True, False),
    "history16": (16, True, True),
    "verified": (16, False, True),
}


def ranked(raw):
    # top16 resolves the boundary tie by ascending token ID.
    ids = top16(raw)
    order = raw.gather(-1, ids).argsort(dim=-1, descending=True, stable=True)
    return ids.gather(-1, order)


def allowed(core, prefix, prior, committed, fork, mode):
    if mode == "context":
        return torch.cat([core, prefix[-CONTEXT:]]).unique(sorted=True)
    k, use_fork, remember = MODES[mode]
    if (prior.ndim != 2 or prior.size(1) != 16 or not 1 <= committed <= min(16, len(prior))
            or fork.ndim != 2 or fork.size(1) != 16 or committed + len(fork) > 16):
        raise ValueError("Expected scores from exactly one prior verification and its committed history")
    rows = prior[-(WINDOW if remember else committed):, :k]
    entries = [core, prefix[-CONTEXT:], rows.flatten()]
    if use_fork:
        entries.append(fork[:, :k].flatten())
    return torch.cat(entries).unique(sorted=True)


def walk(seq, start, prior, core, mode, propose, rejected):
    prompt = start
    n = len(seq) - start - 1
    if not 0 < start < len(seq)-1 or len(prior) != n:
        raise ValueError("Expected one prefill row and the committed history")
    consumed = 1
    fork = prior[:0]
    single = mode in SINGLE_IDS
    base = ("verified" if mode.startswith("verified-") else "context") if single else mode
    if base == "rejected":
        base = "verified"
    suggestions = core[:0]
    totals = Counter(novel=0, next_added=0, accepted_added=0)
    while start < len(seq)-1:
        i = start-prompt
        keep = allowed(core, seq[:start+1], prior[:i+1], consumed, fork, base)
        added = suggestions.unique()
        if len(added):
            added = added[~torch.isin(added, keep)]
            keep = torch.cat([keep, added]).sort().values
        guesses = propose(i, keep)
        if guesses.ndim != 1 or not 1 <= len(guesses) <= 15 or not torch.isin(guesses, keep).all():
            raise ValueError("Proposal outside the selected vocabulary")
        remaining = seq[start+1:]
        consumed = progress(guesses.tolist(), remaining.tolist())
        totals["rounds"] += 1
        totals["size"] += len(keep)
        totals["available"] += int((keep == remaining[0]).any())
        if len(added):
            # Measure only after the proposal is fixed. Never count the correction.
            check = min(len(guesses), len(remaining))
            hit = (guesses[:check] == remaining[:check]).long().cumprod(0).bool()
            totals["novel"] += len(added)
            totals["next_added"] += int((added == remaining[0]).any())
            totals["accepted_added"] += int(torch.isin(guesses[:check][hit], added).sum())
        start += consumed
        suggestions, fork = core[:0], prior[:0]
        if (start < len(seq)-1 and consumed <= len(guesses)
                and (single or mode == "rejected" or (base in MODES and MODES[base][1]))):
            bad = guesses[consumed-1:]
            if bad[0] == seq[start]:
                raise ValueError("The rejected path starts with a committed token")
            if single and mode.endswith("proposal"):
                suggestions = bad
            else:
                fork = rejected(start, bad)
                if fork.shape != (len(bad), 16):
                    raise ValueError("Missing prior verification rows")
                if single:
                    suggestions, fork = fork[:, 0], prior[:0]
                elif mode == "rejected":
                    suggestions, fork = fork.flatten(), prior[:0]
    return dict(starts=n, **totals)


class SavedReader(TableReader):
    """Save the candidate-independent DSpine computation for a single prompt."""
    def select(self, scores, stash, ids):
        self.frames.append((scores, stash, ids))
        # predict() crops the speculative block immediately. Each new anchor
        # comes from the reference and has no dependence on this placeholder.
        return ids[:, 1:]

    def propose(self, i, keep):
        scores, stash, ids = self.frames[i]
        candidates = keep[top16(scores.index_select(-1, keep))]
        b = self.bridge
        return select_reference(stash, b.norm, candidates, ids, b.head, b.tg, b.tsv, b.bias)[0]


def compare(net, dspark, rival, prompt, answer, order, *, modes=MODES):
    from transformers import DynamicCache
    seq = torch.tensor(prompt+answer)
    starts = torch.arange(len(prompt), len(seq)-1)
    out = net.model(input_ids=seq[None], output_hidden_states=True, use_cache=True)
    cache = out.past_key_values
    prior = ranked(net.get_output_embeddings()(out.last_hidden_state[0, starts-1]))
    layers = dspark.target_layer_ids
    if list(layers) != list(rival.model.target_layer_ids):
        raise ValueError("Drafter feature taps differ")
    features = torch.cat([out.hidden_states[j+1] for j in layers], -1)
    del out
    saved = {}
    base = scores(dspark, features, seq[None], starts, 11, "stair")
    def propose(i, keep):
        return chain(dspark.markov_head, base[i], seq[len(prompt)+i], keep)
    def run(key, depth, selector):
        def rejected(start, bad):
            if len(bad) > depth:
                raise ValueError("Rejected path exceeds the proposal depth")
            key = (start, tuple(bad.tolist()))
            if key not in saved:
                saved[key] = reconstruct(net, cache, start, bad, choose=ranked, depth=depth)
            return saved[key]
        for k in CAPS:
            core = order[:k].sort().values
            for mode in modes:
                metrics = walk(seq, len(prompt), prior, core, mode, selector, rejected)
                if modes is MODES:
                    for col in ("novel", "next_added", "accepted_added"):
                        del metrics[col]
                yield dict(model=key, depth=depth, k=k, method=mode, **metrics)
    yield from run("dspark", 11, propose)
    base = None
    reader = rival.refiner
    reader.frames = []
    local = DynamicCache()
    pos = torch.arange(len(seq)+16)[None]
    for start in starts.tolist():
        rival.predict(seq[None, :start+1], start, features[:, local.get_seq_length():start], local, pos)
    yield from run("dspine", 15, reader.propose)
    reader.frames.clear()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out", "transfer"):
        p.add_argument("--"+key, type=Path, required=key != "transfer")
    p.add_argument("--suffix-ids", action="store_true")
    args = p.parse_args()
    modes = ID_STUDY if args.suffix_ids else MODES
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    order = training_ids(args.root)
    path = snapshot(args.root)
    model_path, revision = resolve(args.root, "dspark")
    net = target_model(path, device="cpu", disable_mmap=True)
    dspark = load_model(model_path, "dspark", device="cpu", disable_mmap=True)
    (model, bridge), rev = load_rival(args.root, "dspine", net, "cpu")
    rival = RivalDraft((model, SavedReader(bridge)), "dspine", "fresh", net)
    cases = transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128)
    records = []
    for i, (_, prompt, answer) in enumerate(cases, 11 if args.transfer else 1):
        items = list(compare(net, dspark, rival, prompt, answer, order, modes=modes))
        records.extend(dict(prompt=i, **r) for r in items)
        print("DONE", i, [r["rounds"] for r in items], flush=True)
    if len(records) != (20 if args.transfer else 10)*2*len(CAPS)*len(modes):
        raise ValueError("Incomplete panel")
    path = args.out/("suffix_ids.csv" if args.suffix_ids else "one_round.csv")
    path.write_text(export(records))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               dspark=revision, dspine=rev, panel=PANEL_SHA, order=ORDER_SHA,
               reference=PASS_SHA if args.transfer else TRACE_SHA, sha256=sha_file(path)))


if __name__ == "__main__":
    main()
