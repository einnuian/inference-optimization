"""One artificial request tests the released 15-token baseline and extended queries."""
import argparse
from pathlib import Path
import gc

import torch

from .artifacts import resolve, snapshot, source, target_model
from .decode import generate
from .pilot import load_model, make, replay
from .wide import WIDE, author


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    source(root)
    torch.manual_seed(15)
    net = target_model(snapshot(root), device="cpu", disable_mmap=True)
    prompt = torch.tensor([[17, 10, 17, 28, 19, 10, 19, 28]])
    gold, _ = generate(net, prompt, None, 6, set())
    for key, policies in (("dflash-author", ["fresh"]), ("dspark", WIDE)):
        path, rev = resolve(root, key)
        if key == "dspark":
            draft = load_model(path, key, device="cpu", disable_mmap=True)
        else:
            draft = author(root, path, device="cpu")
        for policy in policies:
            trial = make(draft, key, policy, net)
            ids, events = generate(net, prompt, trial, 6, set(), audit=True)
            replay(events, ids, set(), 6)
            print(key, policy, rev, "matches serial", ids == gold, "width", events[0][0])
            del trial
        del draft
        gc.collect()


if __name__ == "__main__":
    main()
