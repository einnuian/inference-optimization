"""Replay the registered Compact first-choice comparison on a new panel."""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .branch_panel import COUNT, REGISTER, freeze
from .compact import CompactDraft, Config
from .diagnostic import compact_models, frame_for
from .fresh_reference import EOS
from .paired import export
from .rounding import platform
from .width_probe import evaluate
from .width_students import COHORTS


LOCK_RELEASE = "aafad0944efc8ce399415208a92c70932989d49f"
PROTOCOLS = ("recorded_causal", "streamed")
MODELS = {name: (key, int(tag.rsplit("-", 1)[-1])) for tag, c in COHORTS.items()
          for key, (_, name, _) in c.items()}
WEIGHTS = {name: h for c in COHORTS.values() for _, name, h in c.values()}


def locked(root, study, lock, checksum):
    if sha_file(lock/"panel.json") != checksum:
        raise ValueError("Changed registered group receipt")
    info = read(lock/"panel.json")
    plan, cases = freeze(root, study)
    if (info != dict(plan, release=LOCK_RELEASE, members=sha_file(lock/"members.json"))
            or read(lock/"members.json") != cases or info["register"] != REGISTER):
        raise ValueError("Independent reconstruction of the registered groups failed")
    return plan, cases


def streamed(target, prefix, limit, eos, config=Config()):
    """Consume the anchor in a separate Qwen call and continue one token at a time."""
    if len(prefix) < 2 or not 1 <= limit <= config.slots:
        raise ValueError("Require prior tokens, an anchor and an eligible horizon")
    ids = torch.tensor([prefix], dtype=torch.long)
    pre = target.model(input_ids=ids[:, :-1], output_hidden_states=True, use_cache=True)
    states = [pre.hidden_states[i+1][0, -config.window:].clone() for i in config.taps]
    cache = pre.past_key_values
    token = ids[:, -1:]
    truth = []
    for j in range(limit):
        if cache.get_seq_length() != len(prefix)-1+j:
            raise ValueError("Qwen cache diverged from the greedy history")
        out = target.model(input_ids=token, past_key_values=cache, use_cache=True)
        value = target.get_output_embeddings()(out.last_hidden_state[:, -1:])
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite reference scores")
        token = value.argmax(-1)
        truth.append(int(token[0, 0]))
        if truth[-1] in eos:
            break
        cache = out.past_key_values
    return dict(previous=ids[0, -1:].clone(), memory=states, greedy=truth)


def frames(target, row, spec, eos):
    """Use the original causal pass and the alternate pass at exactly the same cut."""
    cut, limit = spec["cut"], spec["limit"]
    prefix = row["prompt_ids"]+row["completion_ids"][:cut]
    if (digest(prefix) != spec["prefix"] or digest(row["id"]) != spec["turn"]
            or min(7, len(row["completion_ids"])-cut) != limit):
        raise ValueError("Different cut, handoff or horizon")
    frame, label = frame_for(target, row, spec["index"], eos, cut=cut)[:2]
    # A public-format score row never carries raw token IDs. The model receives
    # exactly one confirmed anchor even if the causal pass has later positions.
    frame = dict(memory=frame["memory"], previous=frame["previous"][:1].clone(), greedy=frame["greedy"])
    other = streamed(target, prefix, limit, eos)
    if label["recorded"] != limit or label["group"] != spec["group"]:
        raise ValueError("Changed conversation or reply")
    for f in (frame, other):
        seq = f["greedy"]
        if (f["previous"].tolist() != [prefix[-1]] or not 1 <= len(seq) <= limit
                or any(s in eos for s in seq[:-1]) or len(seq) < limit and seq[-1] not in eos
                or any(len(h) != min(len(prefix)-1, 32) for h in f["memory"])):
            raise ValueError("Invalid history or reference length")
    return frame, other


def per_case(index, pair, models, drafts):
    saved, live = (v["greedy"] for v in pair)
    common = next((j for j, (a, b) in enumerate(zip(saved, live)) if a != b), min(len(saved), len(live)))
    if common == min(len(saved), len(live)) and saved != live:
        raise ValueError("Impossible stop inside a common greedy prefix")
    rows = []
    for protocol, frame in zip(PROTOCOLS, pair, strict=True):
        for name, (key, seed) in MODELS.items():
            trial = evaluate(models[name], drafts[name], frame)
            rows.append(dict(window=index, protocol=protocol, model=key, seed=seed,
                             same_reference=int(saved == live), common=common, **trial))
    return rows


def prepare(args):
    """Load exactly the serialized registration, validation identities and weights."""
    if torch.get_num_threads() != 16:
        raise ValueError("Use the same CPU thread count as the development replay")
    plan, cases = locked(args.root, args.study, args.lock, args.checksum)
    path = snapshot(args.root)
    if sorted(read(path/"generation_config.json")["eos_token_id"]) != EOS:
        raise ValueError("Changed stop token set")
    parent = args.root/"research-reuse-dec12"
    paths = [parent/d/"fixed-0256.pt" for c in COHORTS.values() for d, _, _ in c.values()]
    models, hashes = compact_models(paths)
    if hashes != WEIGHTS:
        raise ValueError("Mismatched Compact checkpoints")
    net = target_model(path, device="cpu", disable_mmap=True)
    drafts = {k: CompactDraft(m, net, "fresh") for k, m in models.items()}
    return plan, cases, hashes, net, models, drafts


@torch.inference_mode()
def run(args):
    plan, cases, hashes, net, models, drafts = prepare(args)
    rows = []
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                 split="validation_selection", revision=TARGET)) as valid:
        if valid.sha256 != read(folder/"manifest.json")["files"][valid.path.name]:
            raise ValueError("Validation source changed during the replay")
        for i, case in enumerate(cases, 1):
            pair = frames(net, valid[case["index"]], case, set(EOS))
            rows.extend(per_case(i, pair, models, drafts))
            if i % 8 == 0:
                print("CONFIRM", i, "of", COUNT, flush=True)
    if len(rows) != COUNT*len(WEIGHTS)*len(PROTOCOLS):
        raise ValueError("Incomplete matched trial")
    args.out.mkdir(parents=True, exist_ok=False)
    csv = args.out/"matches.csv"
    csv.write_text(export(rows))
    write_json(args.out/"study.json", dict(plan, release=os.environ["REUSE_COMMIT"], lock=args.checksum,
               weights=hashes, platform=platform(), matches=sha_file(csv)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "study", "out", "lock"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--checksum", required=True)
    run(parser.parse_args())
