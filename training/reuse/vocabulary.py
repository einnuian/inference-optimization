"""Replay training-only vocabulary reduction and causal updates on two released drafters.

The CPU study masks dense scores before selecting the shortlist. It measures
which proposals would survive. GPU measurements must include all gathering,
projection, tie handling and list maintenance in the timed request.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import PANEL_SHA, digest, resolve, snapshot, source, target_model
from .decode import decode_head
from .extension import counts, scores, visits
from .fork import pack, progress_on_reference
from .grid import PASS_SHA, TableReader, label, transfer_rows
from .mtp_tree import Grid, factors
from .paired import export
from .pilot import load_model
from .rivals import RivalDraft, load_rival
from .spine import transition_scores
from .supervision import selection
from .train import BATCH, DATA_SHA, STEPS, check_data
from .trajectory import TRACE_SHA, references

SIZES = (512, 2048, 8192, 32768)
CONTEXT = 512
WINDOW = 32


def frequency_order(root):
    """Rank all answer tokens in the frozen training order, including rare ones."""
    folder = root/"data/local-round1"
    counts = Counter()
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as tr, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as val:
        check_data(folder, tr, val)
        for i in selection(tr, STEPS*BATCH):
            counts.update(tr[i]["completion_ids"])
    if sum(counts.values()) != 14498356 or min(counts) < 0 or max(counts) >= 151936:
        raise ValueError("Answer positions changed")
    return torch.tensor(sorted(counts, key=lambda i: (-counts[i], i)))


def history(seq, prompt, prior, start):
    """The anchor is known. Its own logits and every later row are unavailable.

    prior[0] comes from the last prompt token. prior[start-prompt] predicts
    the current anchor. These rows already exist at the end of verification.
    """
    if not (seq.ndim == 1 and prior.ndim == 2 and 1 <= prompt <= start < len(seq)
            and start-prompt < len(prior)):
        raise ValueError("Invalid anchor")
    stop = start-prompt+1
    tokens = seq[max(0, start+1-CONTEXT):start+1]
    recent = prior[max(0, stop-WINDOW):stop].flatten()
    return tokens, recent


def vocabularies(order, seq, prompt, prior, sizes=SIZES):
    n = len(seq)-prompt-1
    if (n <= 0 or len(order.unique()) != len(order) or min(sizes) < 16 or max(sizes) > len(order)
            or len(prior) != n):
        raise ValueError("Invalid vocabulary study")
    yield ("full", 0), None
    pairs = [history(seq, prompt, prior, start) for start in range(prompt, len(seq)-1)]
    for k in sizes:
        core = order[:k]
        yield ("fixed", k), [core.sort().values]*n
        for policy in ("context", "verified"):
            if k == max(sizes) and len(sizes) > 1:
                continue
            yield (policy, k), [torch.cat([core, tokens] + ([recent] if policy == "verified" else []))
                                .unique(sorted=True) for tokens, recent in pairs]


def padded(parts):
    width = max(map(len, parts))
    ids = torch.zeros((len(parts), width), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(parts):
        ids[i,:len(row)] = row
        valid[i,:len(row)] = True
    return ids, valid


def top16(values):
    """Select 16 ranked tokens with deterministic smallest-token tie breaks."""
    if values.size(-1) < 16:
        raise ValueError("Too few candidates")
    thresh = values.topk(16, sorted=False).values.amin(-1, keepdim=True)
    better = values > thresh
    equal = values == thresh
    take = better | (equal & (equal.int().cumsum(-1) <= 16-better.sum(-1, keepdim=True)))
    if not torch.isfinite(thresh).all() or not (take.sum(-1) == 16).all():
        raise ValueError("Expected 16 distinct finite candidates")
    return take.nonzero()[:, -1].view(*values.shape[:-1], 16)


def dspark_grid(head, base, anchor, parts):
    """Recompute the whole greedy chain under each allowed set of token IDs."""
    n, d, _ = base.shape
    prev, sources, candidates, exact = anchor, [], [], []
    if parts is not None:
        allowed, valid = padded(parts)
    for raw in base.unbind(1):
        sources.append(prev)
        hint = raw + head.compute_step_bias(prev, None)
        if parts is None:
            cand = top16(hint)
        else:
            restricted = hint.gather(1, allowed).masked_fill(~valid, -torch.inf)
            cand = allowed.gather(1, top16(restricted))
        z = hint.gather(1, cand)
        prev = cand.gather(1, z.argmax(-1, keepdim=True)).squeeze(-1)
        candidates.append(cand)
        exact.append(z)
    cand, source = torch.stack(candidates,1), torch.stack(sources,1)
    prev = torch.cat([anchor[:,None,None].expand(n,1,16), cand[:,:-1]],1)
    codes, w = factors(head, prev)
    chosen = w.index_select(0, cand.flatten()).view(n,d,16,-1)
    values = base.gather(-1,cand).unsqueeze(2) + codes @ chosen.transpose(-1,-2)
    values = torch.where((prev == source[:,:,None]).unsqueeze(-1),
                         torch.stack(exact,1).unsqueeze(2), values)
    return Grid(cand, values.float())


def summarize(grid, answer, parts):
    n = len(answer)-1
    truth = torch.stack([label(cand, answer[i+1:]) for i,cand in enumerate(grid.candidates)])
    linear = counts(grid.chain().tolist(), answer)
    result = dict(starts=n, sum_vocab=sum(map(len, parts)) if parts is not None else n*151936,
                  available=n if parts is None else sum(int((row==answer[i+1]).any())
                                                        for i,row in enumerate(parts)))
    result["chain"] = len(visits(linear))
    for width in (15, 31):
        tree = pack(grid.scores, width, alternatives=2, path_order=True)
        steps = progress_on_reference(tree, truth, torch.arange(n,0,-1))
        result[f"tree{width}"] = len(visits(steps.tolist()))
    return result


class SplitReader(TableReader):
    """Reuse DSpine's exact pre-write features across every vocabulary choice."""
    def select(self, scores, stash, ids):
        b = self.bridge
        for key, parts in self.specs.items():
            if parts is None:
                cand = top16(scores)
            else:
                kept = parts[self.offset]
                cand = kept[top16(scores.index_select(-1, kept))]
            raw = transition_scores(stash, b.norm, cand, ids, b.head, b.tg, b.tsv, b.bias)
            z = (raw-raw.amax(-1,keepdim=True))/stash[1][1:,None,None].clamp_min(1e-6)
            self.frames[key].append((cand, z))
        c, z = self.frames["full",0][-1]
        return Grid(c[None], z[None]).chain()


def compare(net, dspark, draft, prompt, answer, order):
    from transformers import DynamicCache
    seq = torch.tensor([prompt+answer])
    starts = torch.arange(len(prompt), seq.size(1)-1)
    out = net.model(input_ids=seq, output_hidden_states=True, use_cache=False)
    # One prefill row and each committed input, up to the penultimate anchor.
    prior = top16(net.get_output_embeddings()(out.last_hidden_state[0, starts-1]))
    specs = dict(vocabularies(order, seq[0], len(prompt), prior))
    features = torch.cat([out.hidden_states[i+1] for i in dspark.target_layer_ids], -1)
    if list(dspark.target_layer_ids) != list(draft.model.target_layer_ids):
        raise ValueError("Drafter feature taps differ")
    del out
    reader = draft.refiner
    reader.specs, reader.frames = specs, {key:[] for key in specs}
    cache = DynamicCache()
    pos = torch.arange(seq.size(1)+16)[None]
    for i, start in enumerate(starts.tolist()):
        reader.offset = i
        draft.predict(seq[:, :start+1], start, features[:, cache.get_seq_length():start], cache, pos)
    for (method, k), pairs in reader.frames.items():
        grid = Grid(*(torch.stack(x) for x in zip(*pairs)))
        yield dict(model="dspine", depth=15, method=method, k=k,
                   **summarize(grid, answer, specs[method,k]))
    reader.frames.clear()
    for depth in (7, 11, 15):
        base = scores(dspark, features, seq, starts, depth, "stair")
        anchor = seq[0,starts]
        for (method,k), parts in specs.items():
            grid = dspark_grid(dspark.markov_head, base, anchor, parts)
            if parts is None and not torch.equal(grid.chain(), decode_head(dspark, base, anchor)):
                raise ValueError("Full vocabulary did not reproduce the dense chain")
            yield dict(model="dspark", depth=depth, method=method, k=k,
                       **summarize(grid,answer,parts))
        del base


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for key in ("root","out","transfer"):
        p.add_argument("--"+key, type=Path, required=key != "transfer")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    order = frequency_order(args.root)
    print("TRAINING", len(order), digest(order.tolist()), flush=True)
    path = snapshot(args.root)
    model_path, ds_rev = resolve(args.root, "dspark")
    net = target_model(path, device="cpu", disable_mmap=True)
    dspark = load_model(model_path, "dspark", device="cpu", disable_mmap=True)
    (model, bridge), rev = load_rival(args.root, "dspine", net, "cpu")
    draft = RivalDraft((model, SplitReader(bridge)), "dspine", "fresh", net)
    cases = transfer_rows(args.transfer, path) if args.transfer else references(args.root, path, 128)
    records = []
    for i, (_, prompt, answer) in enumerate(cases, 11 if args.transfer else 1):
        records.extend(dict(prompt=i, **r) for r in compare(net, dspark, draft, prompt, answer, order))
        print("DONE", i, [(r["chain"],r["tree15"]) for r in records if r["prompt"]==i
                          and r["method"]=="full"], flush=True)
    if len(records) != (20 if args.transfer else 10)*44:
        raise ValueError("Incomplete comparison")
    file = args.out/"vocabulary.csv"
    file.write_text(export(records))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               dspark=ds_rev, dspine=rev, panel=PANEL_SHA, order=digest(order.tolist()),
               data=DATA_SHA, reference=PASS_SHA if args.transfer else TRACE_SHA, sha256=sha_file(file)))


if __name__ == "__main__":
    main()
