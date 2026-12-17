"""CPU audit using a real pinned Qwen and the same draft loader as the GPU experiment."""
from __future__ import annotations

import argparse
from contextlib import closing
import gc
from pathlib import Path

import torch

from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..refresh_warmup import sample_cuts
from .artifacts import digest, read, resolve, snapshot, source, target_model
from .compact import Compact, CompactDraft
from .decode import decode_head, generate
from .pilot import GROUPS, load_model, make, replay
from .supervision import distill, selection, validation_cut
from .train import ANCHORS, BATCH, SEED, STEPS, check_data


def check_rows(root, eos):
    data = root / "data/local-round1"
    with closing(RegeneratedRows(data / "train.jsonl", split="train", revision=TARGET)) as tr, \
            closing(RegeneratedRows(data / "validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as val:
        check_data(data, tr, val)
        for rows in [tr, val]:
            print(rows.split, len(rows), rows.conversation_count, rows.completion_tokens, rows.sha256)
        order = selection(tr, STEPS * BATCH)
        valid = [(val[i]["id"], validation_cut(val[i], i)) for i in selection(val, 128)]
        print("validation", len(valid), digest(valid), "order", digest(order))
        slots = [0]*7
        for cursor, idx in enumerate(order):
            answers = tr[idx]["completion_ids"]
            if set(answers[:-1]) & eos:
                raise ValueError("Completion extends beyond EOS")
            cuts = sample_cuts(len(answers), ANCHORS, SEED, cursor)
            for j in range(7):
                slots[j] += sum(c+j < len(answers) for c in cuts)
            if cursor+1 in [256*BATCH, STEPS*BATCH]:
                print("schedule", cursor+1, "anchors", slots[0], "rows", sum(slots),
                      "histogram", slots)
        for i in selection(val, 128):
            if set(val[i]["completion_ids"][:-1]) & eos:
                raise ValueError("Validation answer extends beyond EOS")


def verify_teacher(target, prompt):
    model = Compact()
    row = dict(prompt_ids=prompt[0, :4].tolist(), completion_ids=prompt[0, 4:].tolist())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, v = distill(model, target, row, [0, 1, 3], "prefix")
    loss.backward()
    if not torch.isfinite(v).all() or any(p.grad is None or not torch.isfinite(p.grad).all()
                                          for p in model.parameters()):
        raise AssertionError("Invalid supervision")
    print("Compact backward", v.tolist())
    return model.eval().bfloat16()


@torch.inference_mode()
def exercise(target, compact, prompt, root, eos):
    serial, _ = generate(target, prompt, None, 6, eos)
    print("Reference", serial)
    for rule in ["fresh", "repair", "supported"]:
        generated, events = generate(target, prompt, CompactDraft(compact, target, rule),
                                     6, eos, audit=True)
        replay(events, generated, eos, 6)
        print("Compact", rule, generated, "equals serial", generated == serial)
    for key, _ in GROUPS[1:]:
        path, rev = resolve(root, key)
        draft = load_model(path, key, device="cpu")
        if key != "eagle3":
            base = torch.randn(1, 7, draft.config.vocab_size, dtype=torch.bfloat16)
            hidden = torch.randn(1, 7, draft.config.hidden_size, dtype=torch.bfloat16)
            first = prompt[:, -1]
            greedy, _ = draft.sample_draft_tokens(base, first_prev_token_ids=first, temperature=0.,
                                                   hidden_states=hidden)
            torch.testing.assert_close(decode_head(draft, base, first), greedy)
        generated, events = generate(target, prompt, make(draft, key, "fresh"), 6, eos, audit=True)
        replay(events, generated, eos, 6)
        print(key, rev, generated, "equals serial", generated == serial)
        del draft
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(42)
    source(args.root)
    print("Verifying files and full schedule")
    path = snapshot(args.root)
    eos = set(read(path / "generation_config.json")["eos_token_id"])
    check_rows(args.root, eos)
    print("Installing frozen teacher in RAM")
    target = target_model(path, device="cpu")
    # Artificial IDs exercise the runtime and reveal no user content.
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    compact = verify_teacher(target, prompt)
    exercise(target, compact, prompt, args.root, eos)
    print("Completed CPU integrity checks")


if __name__ == "__main__":
    main()
