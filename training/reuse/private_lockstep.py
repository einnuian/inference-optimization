"""Check every pilot tree and the live KV prefixes after greedy compaction."""
from copy import copy

import torch

from .artifacts import digest
from .packet_decode import generate
from .private_checks import checked_verify
from .tile_graph import TREE
from .tree import follow


def _receipt(audit, rounds):
    return dict(path=digest([audit["ids"], audit["events"]]), rounds=rounds,
                byte_checks=["all_hidden_states", "logits", "tree_kv", "idle_banks", "committed_prefixes"])


def validate(inputs, audit, receipt):
    """Rebuild active owners and committed prefix lengths from the recorded paths."""
    if (audit["method"] != "baseline" or audit["indices"] != list(range(4))
            or len(inputs) != 4 or len(audit["events"]) != 4):
        raise ValueError("Expected the baseline pilot quartet")
    starts = list(map(len, inputs))
    rounds = []
    for step in range(max(map(len, audit["events"]))):
        active = []
        for i, events in enumerate(audit["events"]):
            if step < len(events):
                active.append(i)
            # Paired decoding skips compaction when an answer finishes.
            if step+1 < len(events):
                starts[i] += events[step][2]
        rounds.append(dict(owners=active, prefixes=starts.copy()))
    if not rounds or digest(_receipt(audit, rounds)) != digest(receipt):
        raise ArithmeticError("Incomplete pilot byte checks or changed committed prefixes")


@torch.inference_mode()
def check(engines, prompts, drafts, cap, eos, audit):
    """Replay both verifiers on the same live inputs outside every timed pass."""
    if tuple(engines) not in (("baseline", "grouped"), ("baseline", "wide")):
        raise ValueError("Pair the baseline with grouped attention or wide projections")
    baseline, candidate = engines.values()
    engine = copy(candidate)
    starts = [p.size(1) for p in prompts]
    expected, rounds = [], []

    def verify(blocks):
        outputs = checked_verify(baseline, candidate, blocks)
        step = len(rounds)
        for block, out in zip(blocks, outputs, strict=True):
            i = block.owner
            events = audit["events"][i]
            _, _, n, _, guesses, top, parents = events[step]
            if int(block.slots[0]) != starts[i] or out.logits.argmax(-1)[0].tolist() != top:
                raise ArithmeticError("Pilot cursor or Qwen decisions changed")
            if step+1 < len(events):
                # Every nonterminal step commits the entire accepted path.
                rows, _, _ = follow(guesses, parents, top, eos, cap)
                if len(rows) != n:
                    raise ArithmeticError("Pilot path differs from its accepted advance")
                slots = block.slots.index_select(0, block.slots.new_tensor(rows))
                accepted = engine.banks[i].storage.index_select(-2, slots)
                expected[i][..., starts[i]:starts[i]+n, :].copy_(accepted)
                starts[i] += n
        rounds.append(dict(owners=[b.owner for b in blocks], prefixes=starts.copy()))
        return outputs

    def observe(phase, live):
        if phase == "prefill":
            expected.extend(bank.storage.clone() for bank in engine.banks)
        if phase == "commit":
            for bank, ref, n in zip(engine.banks, expected, starts, strict=True):
                actual = bank.storage[..., :n, :]
                if not torch.equal(actual.view(torch.uint8), ref[..., :n, :].view(torch.uint8)):
                    raise ArithmeticError("Committed KV differs from the independently gathered pilot path")

    engine.verify = verify
    batch, _ = generate(engine, prompts, drafts, TREE, cap, eos, audit=True, observe=observe)
    if batch != list(zip(audit["ids"], audit["events"], strict=True)):
        raise ArithmeticError("Pilot lockstep replay changed a proposal, decision or emitted token")
    return _receipt(audit, rounds)
