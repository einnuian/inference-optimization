"""Compare conditional and recursive guesses on fixed, separated validation groups.

No completion is used as drafter history beyond the anchor. Recompute the
teacher's greedy suffix whenever the stored answer diverges. Keep small, private
CPU feature tensors to score later compact checkpoints on exactly these rows.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, resolve, snapshot, source, target_model
from .compact import Compact, CompactDraft, Config
from .decode import Block, ParallelDraft, decode_head
from .overlap import OverlapDraft
from .pilot import append, load_model
from .selection import FEATURES
from .supervision import selection, validation_cut
from .train import DATA_SHA, check_data

WIDTH = 7


def groups(rows, fixed=128, extra=256):
    """Keep the original screen. Take one additional turn per unused split group."""
    order = selection(rows, len(rows))
    first = order[:fixed]
    seen = {rows[i]["group_id"] for i in first}
    fresh = []
    for i in order[fixed:]:
        if len(fresh) == extra:
            break
        key = rows[i]["group_id"]
        if key not in seen:
            fresh.append(i)
            seen.add(key)
    if len(first) != fixed or len(fresh) != extra:
        raise ValueError("Insufficient validation groups")
    return [("selection", i) for i in first] + [("additional", i) for i in fresh]


def repair_teacher(target, output, at, recorded, forced, eos):
    """Reuse the causal pass up through the first divergent label, then roll forward."""
    if len(forced) != len(recorded) or not 1 <= len(forced) <= WIDTH:
        raise ValueError("Invalid teacher window")
    choices = []
    cache = output.past_key_values
    aligned = True
    for j, (saved, top) in enumerate(zip(recorded, forced)):
        if not aligned:
            token = output.last_hidden_state.new_tensor([[choices[-1]]], dtype=torch.long)
            nxt = target.model(input_ids=token, past_key_values=cache, use_cache=True)
            cache = nxt.past_key_values
            top = int(target.get_output_embeddings()(nxt.last_hidden_state)[0, -1].argmax())
        choices.append(top)
        if top in eos:
            break
        if aligned and top != saved and j+1 < len(forced):
            cache.crop(at+j+1)
            aligned = False
    return choices


def hit_length(guesses, truth):
    if not truth or len(guesses) < len(truth):
        raise ValueError("A full draft and nonempty reference are required")
    return next((j for j, (a, b) in enumerate(zip(guesses, truth)) if a != b), len(truth))


def score(head, block, frame, teacher):
    previous = frame["previous"]
    n = len(previous)
    base = block.base[0, :n]
    forced = base if head is None else base + head.compute_step_bias(previous, None)
    top = teacher.argmax(-1)
    lp = teacher.float().log_softmax(-1)
    lq = forced.float().log_softmax(-1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    if not torch.isfinite(kl).all():
        raise ValueError("Non-finite KL")
    guesses = block.ids[0].tolist()
    greedy = frame["greedy"]
    first = forced[0]
    rank = 1 + int((first > first[top[0]]).sum())
    return dict(hits=hit_length(guesses, greedy), first_rank=rank,
                base_hits=hit_length(block.base[0].argmax(-1).tolist(), greedy),
                forced=(forced.argmax(-1) == top).int().tolist(),
                same_first=int(int(first.argmax()) == guesses[0]),
                kl=kl.tolist())


def frame_for(target, row, index, eos, config=Config(), *, cut=None):
    if cut is None:
        cut, = validation_cut(row, index)
    if not 0 <= cut < len(row["completion_ids"]):
        raise ValueError("Assistant cut outside the recorded answer")
    prefix, reply = row["prompt_ids"], row["completion_ids"]
    at = len(prefix) + cut - 1
    n = min(len(reply)-cut, config.slots)
    recorded = reply[cut:cut+n]
    tokens = torch.tensor([prefix+reply[:cut+n-1]], dtype=torch.long)
    y = target.model(input_ids=tokens, output_hidden_states=True, use_cache=True)
    hidden = y.last_hidden_state[0, at:at+n].clone()
    teacher = target.get_output_embeddings()(hidden)
    forced = teacher.argmax(-1).tolist()
    truth = repair_teacher(target, y, at, recorded, forced, eos)
    memory = [y.hidden_states[i+1][0, max(0, at-config.window):at].clone() for i in config.taps]
    frame = dict(memory=memory, previous=tokens[0, at:at+n].clone(), hidden=hidden, greedy=truth)
    label = dict(id=digest(row["id"]), group=digest(row["group_id"]), cut=cut, start=at,
                 recorded=n, length=len(truth), agreement=hit_length(forced, recorded),
                 first_prob=float(teacher[0].float().softmax(-1).max()))
    return frame, label, y, tokens, teacher


def compact_score(model, target, frame, teacher, *, trace_ranks=False):
    wrapper = CompactDraft(model, target, "fresh")
    memory = model.memory(frame["memory"])
    first = frame["previous"][:1]
    hidden = model(memory, first.new_tensor([len(memory)]), wrapper.embed(first))
    base = wrapper.logits(hidden)
    block = Block(decode_head(wrapper, base, first), base)
    result = score(wrapper.markov_head, block, frame, teacher)
    if trace_ranks:
        from .on_path import rank_path
        result["greedy_ranks"] = rank_path(wrapper.markov_head, block, first, frame["greedy"])
    return result


def read_compact(path, *, receipt=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = payload["signature"]
    if "control" in spec or "batches" in spec:
        from .update_records import read_control
        return read_control(path, payload, receipt)
    if "arms" in spec or "arm" in payload:
        from .shortlist_replay import read_student
        return read_student(path, payload, receipt)
    if "init_seed" in spec and "progress" in payload:
        raise ValueError("Initialization trials require the fixed checkpoint")
    dense_read = "continuation" in spec and spec.get("anchors") == 512
    if dense_read and "progress" in payload:
        raise ValueError("Dense architecture trials require the fixed checkpoint")
    fixed = dense_read or "gate" in spec or "init_seed" in spec or spec.get("continuation") == "adapter"
    if fixed and "progress" not in payload:
        if receipt is None:
            receipt = read(path.parent/"trained.json")
        if sha_file(path) != receipt["fixed_sha256"]:
            raise ValueError("Replay requires the recorded fixed checkpoint")
    if receipt is not None:
        progress = receipt["progress"]
        if digest(spec) != digest(receipt["signature"]):
            raise ValueError("Training and checkpoint signatures disagree")
        if "progress" in payload:
            if digest(payload["progress"]) != digest(progress):
                raise ValueError("Optimizer state and training receipt disagree")
        elif payload["best"]["step"] != progress["validated"]:
            raise ValueError("Expected fixed-update model weights")
    depth = spec.get("capacity")
    if depth is not None:
        from .capacity import OPTIONS, deepen, winner
        parent = winner(depth)
        if ((spec["mode"], spec["anchors"], spec.get("revisit", {}).get("rule")) != OPTIONS[parent]
                or spec["seed"] != 42 or spec["steps"] != 2304 or spec["limit"] != 2304
                or spec["gpu"] != "A6000|l40|l40s" or spec["sampler"] != "matched"
                or spec["selection"] != FEATURES or spec["batch"] != 8 or spec["chunk"] != 64
                or "intervention" in spec):
            raise ValueError("Unrecognized matched depth test")
    expected = asdict(Config()) if depth is None else asdict(Config(layers=4))
    if (spec["model"] != expected or spec["data"] != DATA_SHA or
            spec["teacher"] != TARGET or spec["mode"] not in {"prefix", "uniform", "overlap", "detached"}):
        raise ValueError("Incompatible compact model")
    name = spec["mode"]
    if "init_seed" in spec:
        from .initialization import restore
        model = restore(spec, receipt["progress"])
        variant = spec.get("continuation", "matched")
        name = f"prefix-{variant}-{spec['anchors']}-init{spec['init_seed']}"
    elif "continuation" in spec or "gate" in spec:
        from .continuation import restore
        progress = receipt["progress"] if receipt is not None else payload.get("progress")
        model = restore(spec, progress)
        variant = "gate-" if "gate" in spec else ""
        name = f"prefix-{variant}{model.rule}-{spec['anchors']}"
    elif spec.get("sampler") == "spread":
        from .revisit import ORIGINAL
        from .spacing import verify_exposure
        if (name != "prefix" or spec["order"] != ORIGINAL or spec["anchors"] != 64
                or spec["seed"] != 42 or spec["batch"] != 8 or spec["chunk"] != 64
                or spec["steps"] != 2304 or spec["selection"] != FEATURES
                or (spec["gpu"], spec["limit"]) not in (("cpu", 256), ("A6000|l40|l40s", 2304))
                or {"intervention", "capacity", "revisit", "update_by", "transfer"} & spec.keys()):
            raise ValueError("Changed the 64-start spacing study")
        if receipt is not None:
            verify_exposure(receipt["progress"])
        if "progress" in payload:
            verify_exposure(payload["progress"])
        model = Compact()
        name = "prefix-spread-64"
    elif name in ("overlap", "detached"):
        if name == "detached" and (spec.get("sampler") != "matched" or spec.get("limit") != 256
                                    or spec.get("gpu") != "cpu" or spec.get("anchors") not in {64, 512}):
            raise ValueError("Unknown separate confidence control")
        if (spec.get("selection") != FEATURES or spec.get("sampler") not in {"matched", "assistant"}
                or spec.get("anchors") not in {64, 128, 256, 512}):
            raise ValueError("Unknown overlap training configuration")
        model = OverlapDraft()
        name = f"{name}-{spec['sampler']}-{spec['anchors']}"
    else:
        if spec.get("anchors", 64) != 64:
            from .revisit import ORIGINAL
            from .train import check_prefix_counts
            full = spec.get("gpu") == "A6000|l40|l40s" and spec.get("limit") == 2304
            pilot = spec.get("gpu") == "cpu" and spec.get("limit") == 256
            if (name != "prefix" or spec["anchors"] != 512 or spec.get("sampler") != "matched"
                    or spec.get("selection") != FEATURES or not (full or pilot)
                    or {"intervention", "capacity", "revisit", "update_by", "transfer"} & spec.keys()):
                raise ValueError("Unknown control sampling configuration")
            if full:
                if (spec.get("order") != ORIGINAL or spec.get("chunk") != 64 or spec.get("seed") != 42
                        or spec.get("steps") != 2304 or spec.get("batch") != 8):
                    raise ValueError("Different training inputs for the full prefix comparison")
                if "progress" in payload:
                    check_prefix_counts(payload["progress"])
            name = "prefix-matched-512"
        model = Compact()
    if depth is not None:
        deepen(model)
    model.load_state_dict(payload["model"], strict=True)
    if "revisit" in spec:
        from .revisit import PASSES, TURNS, schedule
        rule = spec["revisit"]["rule"]
        visits = schedule(selection(range(18618), PASSES*TURNS), rule, spec["seed"])
        if (name != "overlap-matched-64" or spec["revisit"] != visits.signature()
                or spec["order"] != digest(visits.order) or spec["limit"] != 2304
                or spec["steps"] != 2304 or spec["chunk"] != 64 or spec["batch"] != 8
                or spec["gpu"] != "A6000|l40|l40s" or "intervention" in spec):
            raise ValueError("Unrecognized repeated-turn training configuration")
        name += "-" + rule
    if depth is not None:
        from .revisit import ORIGINAL
        if ("revisit" not in spec and spec["order"] != ORIGINAL) or parent != name + "-2304":
            raise ValueError("Changed depth control or training order")
        name += "-deep"
    if "intervention" in spec:
        from .extra import PUBLIC_SHA, STATE_SHA
        info = spec["intervention"]
        if info["initial"] != STATE_SHA or info["pool"] != PUBLIC_SHA or name != "prefix":
            raise ValueError("Unrecognized training intervention")
        name = "extra"
    if "progress" in payload:
        step = payload["progress"]["step"]
        if step != spec["steps"] or step != payload["progress"]["validated"]:
            raise ValueError("Require final validated weights for an optimizer checkpoint")
    else:
        step = payload["best"]["step"]
    if ("continuation" in spec or "gate" in spec) and step != spec["limit"]:
        raise ValueError("Compare architecture changes at the same fixed update")
    if "transfer" in spec or spec.get("update_by") == "deepspec":
        from . import dspark_updates
        dspark_updates.verify(spec, step)
        name += "-deepspec"
    elif "update_by" in spec or spec.get("batch", 8) != 8:
        from . import accumulation
        from .train import MILESTONES
        accumulation.verify(spec)
        if step not in accumulation.schedule(spec["batch"], MILESTONES)[1]:
            raise ValueError("Invalid validation checkpoint for this batch")
        if "progress" in payload:
            accumulation.check_counts(spec, payload["progress"])
        name += f"-b{spec['batch']}"
    name += "-" + str(step)
    return name, model.bfloat16().eval().requires_grad_(False), sha_file(path)


def compact_models(paths):
    models, revisions = {}, {}
    study = None
    for p in paths:
        name, model, rev = read_compact(p)
        if name.startswith("prefix-shortlist-"):
            run = sha_file(p.parent/"trained.json")
            if study is not None and run != study:
                raise ValueError("All shortlist arms must come from one joint run")
            study = run
        if name in models:
            raise ValueError("Duplicate checkpoint name")
        models[name], revisions[name] = model, rev
    return models, revisions

def emit(part, frame, result, name, scores):
    result["models"][name] = scores
    label = part.setdefault(result["panel"]+"/"+name, [0, 0, 0, 0])
    label[0] += int(scores["hits"] > 0)
    label[1] += int(scores["hits"] > 1)
    label[2] += int(len(frame["greedy"]) >= 2)
    label[3] += 1


def validate(args, target, rows, models, revisions, eos):
    released = {}
    for key in ("dspark", "dflash-deepspec"):
        path, revisions[key] = resolve(args.root, key)
        released[key] = load_model(path, key, device="cpu", disable_mmap=True)
    work = groups(rows, extra=args.extra)
    stats, files, chunk = {}, {}, []
    start = time.monotonic()
    with (args.out / "predictions.jsonl").open("x") as stream:
        for position, (panel, i) in enumerate(work, 1):
            frame, label, y, tokens, teacher = frame_for(target, rows[i], i, eos)
            label.update(panel=panel, models={})
            for name, model in released.items():
                a = label["start"]
                wrapper = ParallelDraft(model, "fresh")
                pos = torch.arange(a+WIDTH)[None]
                wrapper.begin(tokens[:, :a+1], y, pos, a)
                block, _ = wrapper.propose(tokens[:, :a+1], a)
                emit(stats, frame, label, name, score(model.markov_head, block, frame, teacher))
            del y
            for name, model in models.items():
                emit(stats, frame, label, name, compact_score(model, target, frame, teacher))
            append(stream, label)
            chunk.append(dict(id=label["id"], **frame))
            if len(chunk) == 32 or position == len(work):
                part = args.out / f"validation-{position:04d}.pt"
                torch.save(chunk, part)
                files[part.name] = sha_file(part)
                chunk.clear()
            if position == 1 or position % 16 == 0:
                print("PAIRED", position, round(time.monotonic()-start, 1), stats, flush=True)
    return files, stats


def replay(args, target, models):
    manifest = read(args.replay/"complete.json")
    data = args.replay/"predictions.jsonl"
    if (sha_file(data) != manifest["sha256"] or manifest["teacher"] != TARGET or
            manifest["data"] != DATA_SHA or not manifest["features"]):
        raise ValueError("Unverified teacher features")
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    stats, count = {}, 0
    trace_frame = None
    with (args.out / "predictions.jsonl").open("x") as stream:
        for path, checksum in sorted(manifest["features"].items()):
            if Path(path).name != path or sha_file(args.replay/path) != checksum:
                raise ValueError("Changed features")
            for frame in torch.load(args.replay/path, map_location="cpu", weights_only=True):
                row = rows[count]
                if frame["id"] != row["id"] or len(frame["greedy"]) != row["length"]:
                    raise ValueError("Changed row order")
                teacher = target.get_output_embeddings()(frame["hidden"])
                row["models"] = {}
                for name, model in models.items():
                    metrics = compact_score(model, target, frame, teacher, trace_ranks=args.trace_ranks)
                    emit(stats, frame, row, name, metrics)
                if row["id"] == args.trace_window:
                    if trace_frame is not None:
                        raise ValueError("Repeated window identifier")
                    trace_frame = frame, row["models"]
                append(stream, row)
                count += 1
    if count != len(rows):
        raise ValueError("Missing rows")
    if args.trace_window is not None:
        from .rounding import platform, probe
        if trace_frame is None:
            raise ValueError("Window identifier missing from verified replay")
        frame, observed = trace_frame
        results = {k: probe(m, target, frame, observed[k]["hits"]) for k, m in models.items()}
        write_json(args.out/"rounding.json", dict(window=args.trace_window,
                   platform=platform(), results=results))
    return {}, stats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compact", type=Path, nargs="+", required=True)
    parser.add_argument("--extra", type=int, default=256)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--trace-ranks", action="store_true", help="Audit each greedy continuation after drafting")
    parser.add_argument("--trace-window", help="Inspect CPU arithmetic on one recorded window after replay")
    args = parser.parse_args()
    if args.trace_ranks and args.replay is None:
        parser.error("--trace-ranks requires --replay")
    if args.trace_window is not None and args.replay is None:
        parser.error("--trace-window requires --replay")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.extra < 0:
        raise ValueError("Invalid validation cohort")
    models, revisions = compact_models(args.compact)
    print("CHECKPOINTS", revisions, flush=True)
    source(args.root)
    path = snapshot(args.root)
    target = target_model(path, device="cpu", disable_mmap=True)
    if args.replay:
        features, summary = replay(args, target, models)
    else:
        data = args.root / "data/local-round1"
        eos = set(read(path / "generation_config.json")["eos_token_id"])
        with closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as tr, \
                closing(RegeneratedRows(data/"validation-selection.jsonl",
                                        split="validation_selection", revision=TARGET)) as rows:
            check_data(data, tr, rows)
            features, summary = validate(args, target, rows, models, revisions, eos)
    audit = {"rounding_sha256": sha_file(args.out/"rounding.json")} if args.trace_window else {}
    write_json(args.out/"complete.json", dict(revisions=revisions, teacher=TARGET, data=DATA_SHA, **audit,
               release=os.environ["REUSE_COMMIT"], torch=str(torch.__version__), summary=summary,
               sha256=sha_file(args.out/"predictions.jsonl"), features=features,
               replay=sha_file(args.replay/"complete.json") if args.replay else None))
    print("First, both, eligible pairs, total", summary)


if __name__ == "__main__":
    main()
