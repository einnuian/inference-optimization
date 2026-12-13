"""Exercise the registered DSpine projections with real weights before GPU timing."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, panel, snapshot, source, target_model
from .forecast_checks import ADVANCES, LENGTHS, forced, prepare, validate
from .narrow import ORDER_SHA, training_ids
from .native_panel import LIMIT
from .paired import export
from .peers import catalog
from .rivals import load_rival
from .rounding import platform


@torch.inference_mode()
def run(args):
    source(args.root)
    path = snapshot(args.root)
    warm, _ = panel(path, 10, 128, device="cpu")
    order = training_ids(args.root)
    net = target_model(path, device="cpu", disable_mmap=True)
    parts, revision = load_rival(args.root, "dspine", net, "cpu")
    if revision != catalog()["models"]["dspine"]["revision"] or torch.get_num_threads() != 16:
        raise ValueError("Changed CPU worker or model revision")
    control, runners = prepare(parts, net, LIMIT, order, capture=False)
    rows = []
    for (key, prompt), n in zip(warm, LENGTHS, strict=True):
        length = n+sum(ADVANCES)+1
        tokens = prompt.repeat(1, 1+length//prompt.size(1))[:, :length].contiguous()
        states = net.model(input_ids=tokens, output_hidden_states=True, use_cache=False).hidden_states
        rows.extend(forced(control, runners, order, tokens, states, n))
        print("PACKED", key, n, len(rows), flush=True)
    validate(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    csv = args.out/"checks.csv"
    csv.write_text(export(rows))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               dspine=revision, order=ORDER_SHA, panel=PANEL_SHA, platform=platform(), checks=sha_file(csv)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
