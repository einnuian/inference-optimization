"""Check learnability and teacher history on disjoint windows in the training split."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import math
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..refresh_warmup import sample_cuts
from .artifacts import device_info, digest, read, snapshot, target_model
from .compact import Compact, CompactDraft, Config
from .decode import decode_head
from .diagnostic import compact_score, read_compact
from .overlap import OverlapDraft, components, objective, slot_weights
from .paired import export, load
from .readout import frames
from .supervision import loss_and_stats, selection
from .train import ANCHORS, BATCH, DATA_SHA, SEED, check_data, learning_rate


def windows(train, batch=BATCH, anchors=8, config=Config()):
    """Choose label-disjoint original training draws before observing any outcomes."""
    seen, examples = set(), []
    for cursor, index in enumerate(selection(train, len(train))):
        row = train[index]
        if row["group_id"] in seen:
            continue
        length = len(row["completion_ids"])
        cuts = []
        for p in sample_cuts(length, ANCHORS, SEED, cursor):
            if (p+config.slots <= length and len(row["prompt_ids"])+p-1 >= config.window
                    and all(abs(p-q) >= config.slots for q in cuts)):
                cuts.append(p)
                if len(cuts) == (2 if len(examples) < batch else 1)*anchors:
                    break
        else:
            continue
        seen.add(row["group_id"])
        examples.append((index, cuts))
        if len(examples) == 2*batch:
            return examples
    raise ValueError("Insufficient distinct training groups")


@dataclass
class Batch:
    features: list
    previous: torch.Tensor
    hidden: torch.Tensor
    teacher: torch.Tensor
    actual: torch.Tensor
    valid: torch.Tensor

    def base(self, model, target):
        n = len(self.hidden)
        end = torch.arange(1, n+1, device=self.hidden.device)*model.c.window
        bank = model.memory(self.features)
        prev = target.get_input_embeddings()(self.previous)
        h = model(bank, end, prev[:, 0])
        raw = target.get_output_embeddings()(h)
        return h, raw, raw + model.correction(prev)

    def loss(self, model, target, mode, turns):
        h, _, draft = self.base(model, target)
        if turns <= 0 or len(h) % turns:
            raise ValueError("Expected equal counts per training turn")
        # The full study normalizes each turn before averaging gradients.
        if mode == "overlap":
            z = model.previous(target.get_input_embeddings()(self.previous))
            confidence = model.confidence_logits(h, z)
            pieces = [t.chunk(turns) for t in (draft, self.teacher, self.actual, confidence,
                                               slot_weights(self.valid))]
            return torch.stack([objective(components(*p)[0], p[-1].sum())
                                for p in zip(*pieces)]).mean()
        parts = [t.chunk(turns) for t in (h, draft, self.hidden, self.teacher, self.actual, self.valid)]
        return torch.stack([loss_and_stats(*z, mode=mode)[0] for z in zip(*parts)]).mean()


def mask_until_eos(ids, eos):
    stops = torch.zeros_like(ids, dtype=torch.bool)
    for tok in eos:
        stops |= ids == tok
    return (stops.long().cumsum(1) - stops.long()) == 0


def combine(samples, head, eos, *, greedy):
    features, previous, hidden, actual = zip(*samples)
    hidden = torch.stack(hidden)
    teacher = torch.stack([head(h[None])[0] for h in hidden.flatten(0, 1)]).view(*hidden.shape[:2], -1)
    actual = teacher.argmax(-1) if greedy else torch.stack(actual)
    return Batch([torch.cat(group, dim=0) for group in zip(*features)], torch.stack(previous),
                 hidden, teacher, actual, mask_until_eos(actual, eos))


@torch.no_grad()
def make_batches(target, train, order, eos, config=Config()):
    """Build both supervision arms with identical anchor features.

    A single causal pass per turn gives the stored-history targets. Walk
    the cuts backwards so the unmodified prefix survives each cache crop.
    """
    data = {"fit": [], "near": [], "other": [], "stored": []}
    head = target.get_output_embeddings()
    d = config.slots
    for j, (index, cuts) in enumerate(order):
        row = train[index]
        ids = torch.tensor(row["prompt_ids"] + row["completion_ids"], device=head.weight.device)
        full = target.model(input_ids=ids[None], use_cache=True, output_hidden_states=True)
        cache = full.past_key_values
        for z, cut in sorted(enumerate(cuts), key=lambda pair: -pair[1]):
            a = len(row["prompt_ids"])+cut-1
            key = "other" if j >= len(order)//2 else ("fit" if z < len(cuts)//2 else "near")
            if a < config.window or a+d >= len(ids):
                raise ValueError("Expected a full memory and label window")
            features = [full.hidden_states[i+1][0, a-config.window:a].clone() for i in config.taps]
            h = full.last_hidden_state[0, a:a+d].clone()
            if key == "fit":
                data["stored"].append((features, ids[a:a+d].clone(), h, ids[a+1:a+d+1].clone()))
            cache.crop(a+1)
            states, prev = [h[0]], [ids[a]]
            for _ in range(d-1):
                token = head(states[-1][None]).argmax(-1)
                out = target.model(input_ids=token[None], past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                prev.append(token[0])
                states.append(out.last_hidden_state[0, 0].clone())
            data[key].append((features, torch.stack(prev), torch.stack(states), None))
        del full, cache
    result = {k: combine(values, head, eos, greedy=k != "stored") for k, values in data.items()}
    # A change in matrix shape can change a tied argmax. Use the same head
    # shape for generation and for every target in the greedy loss.
    for k, batch in result.items():
        if k == "stored":
            continue
        chosen = batch.previous[:, 1:]
        check = batch.teacher[:, :-1].argmax(-1)
        if not torch.equal(chosen, check):
            raise ValueError("A teacher row changed its decision after batching")
    return result


def summarize(guess, forced, labels, valid):
    if (labels.ndim != 2 or labels.size(1) != 7 or not len(labels) or guess.shape != labels.shape or forced.shape != labels.shape or valid.shape != labels.shape
            or not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any()):
        raise ValueError("Invalid answer windows")
    matched = ((guess == labels) & valid).long().cumprod(1)
    eligible = valid.all(1)
    return dict(n=len(matched), first=int(matched[:, 0].sum()), both=int(matched[:, 1].sum()),
                n2=int(valid[:, 1].sum()), all_seven=int(matched[:, -1].sum()), n7=int(eligible.sum()),
                consecutive=int(matched.sum()), forced=int(((forced == labels) & valid).sum()),
                tokens=int(valid.sum()))


@torch.no_grad()
def evaluate(model, target, batch):
    _, base, draft = batch.base(model, target)
    guesses = decode_head(CompactDraft(model, target, "fresh"), base, batch.previous[:, 0])
    return summarize(guesses, draft.argmax(-1), batch.actual, batch.valid)


def run_arm(target, batches, mode, source, *, turns=BATCH, config=Config(), steps=(0, 16, 64, 128, 256)):
    device = batches["fit"].previous.device
    torch.manual_seed(SEED)
    model = (OverlapDraft(config) if mode == "overlap" else Compact(config)).to(device)
    cast = device.type == "cuda" or target.get_output_embeddings().weight.dtype == torch.bfloat16
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate(1), betas=(.9, .95),
                                  weight_decay=.01, fused=device.type == "cuda")
    start, records = time.perf_counter(), []
    for step in range(steps[-1]+1):
        if step:
            model.train()
            optimizer.param_groups[0]["lr"] = learning_rate(step)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cast):
                loss = batches[source].loss(model, target, mode, turns)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if step in steps:
            model.eval()
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cast):
                value = float(batches[source].loss(model, target, mode, turns))
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite objective")
                for panel in ("fit", "near", "other"):
                    metrics = evaluate(model, target, batches[panel])
                    records.append(dict(training=source, mode=mode, step=step,
                                        panel=panel, loss=value, **metrics))
            print("CHECK", source, mode, step, [r["consecutive"] for r in records[-3:]],
                  round(time.perf_counter()-start, 1), flush=True)
    return records


@torch.no_grad()
def parity(target, args):
    """Recompute the CPU control on this GPU with the exact same feature tensors."""
    name, model, revision = read_compact(args.compact)
    if name != "prefix-2304" or read(args.replay/"complete.json")["revisions"][name] != revision:
        raise ValueError("The compact weights differ from replay")
    model.cuda()
    stream = frames(args.features)
    result = Counter()
    for row in load([args.features, args.replay]):
        x = next(stream)
        if row["id"] != x["id"]:
            raise ValueError("Misaligned frame")
        if row["panel"] != "additional":
            continue
        x.update(memory=[t.cuda() for t in x["memory"]], previous=x["previous"].cuda(),
                 hidden=x["hidden"].cuda())
        teacher = target.get_output_embeddings()(x["hidden"])
        v = compact_score(model, target, x, teacher)
        ref = row["models"][name]
        result.update(n=1, first=int(v["hits"] > 0), matches=v["hits"],
                      teacher_first_changed=int(int(teacher[0].argmax()) != x["greedy"][0]),
                      first_changed=int(bool(v["hits"]) != bool(ref["hits"])),
                      prefix_changed=int(v["hits"] != ref["hits"]),
                      forced_changed=int(v["forced"] != ref["forced"]))
    if result["n"] != 256 or next(stream, None) is not None:
        raise ValueError("Incomplete paired sample")
    return dict(result)


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out", "features", "replay", "compact"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--gpu", required=True, choices=("A6000", "L40", "L40S"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    info = device_info(args.gpu)
    path = snapshot(args.root)
    target = target_model(path, disable_mmap=True)
    checks = parity(target, args)
    print("PARITY", checks, flush=True)
    write_json(args.out/"parity.json", checks)
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as rows, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as v:
        check_data(folder, rows, v)
        order = windows(rows)
        batches = make_batches(target, rows, order, set(read(path/"generation_config.json")["eos_token_id"]))
    clean, stored = batches["fit"], batches["stored"]
    changed = ((clean.previous != stored.previous) & clean.valid).any(1)
    print("Changed histories", int(changed.sum()), "of", len(changed), flush=True)
    records = []
    for source in ("stored", "fit"):
        for mode in ("prefix", "uniform"):
            records.extend(run_arm(target, batches, mode, source))
    file = args.out/"fit.csv"
    file.write_text(export(records))
    write_json(args.out/"study.json", dict(identity=info, data=DATA_SHA, order=digest(order),
               parity=checks, changed=int(changed.sum()), anchors=len(changed), sha256=sha_file(file)))


if __name__ == "__main__":
    main()
