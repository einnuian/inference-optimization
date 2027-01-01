"""Check Compact tree ownership while the active packet shrinks and refills."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn

from test_packet_decode import system
from test_paired_decode import output
from training.reuse.compact import Compact, Config
from training.reuse.compact_group import CompactOwner, GroupedCompact
from training.reuse.draft_replay import subsets
from training.reuse.group_graph import same
from training.reuse.packet_decode import generate, proposal


def setup():
    torch.manual_seed(135)
    c = Config(target=16, vocab=64, taps=(0, 1), window=6, width=16, ffn=32, heads=2, layers=1, rank=8)
    model = Compact(c).eval().requires_grad_(False)
    embed = nn.Embedding(c.vocab, c.target).eval().requires_grad_(False)
    head = nn.Linear(c.target, c.vocab, bias=False).eval().requires_grad_(False)
    target = NS(get_input_embeddings=lambda: embed, get_output_embeddings=lambda: head)
    states = [CompactOwner(model, target) for _ in range(4)]
    requests = []
    for i, n in enumerate((1, 5, 6, 19)):
        tokens = torch.randint(0, c.vocab, (1, 64))
        x = embed(tokens[:, :n])
        states[i].begin(tokens, NS(hidden_states=(None, x, -x)), None, n)
        cache = NS(size=n)
        cache.get_seq_length = lambda cache=cache: cache.size
        requests.append(NS(buffer=tokens, owner=i, cache=cache, draft=states[i]))
    return states, requests, GroupedCompact(states, fixed=False)


class CompactGroupTest(TestCase):
    @torch.inference_mode()
    def test_all_subsets_use_one_head_and_private_mixers(self):
        states, requests, group = setup()
        refs = [(d.propose(r.buffer, r.cache.size)[0].ids, d.refiner.tree)
                for d, r in zip(states, requests, strict=True)]
        heads, mixers = [], []
        states[0].head.register_forward_pre_hook(lambda m, x: heads.append(tuple(x[0].shape)))
        states[0].model.register_forward_pre_hook(lambda m, x: mixers.append(tuple(x[0].shape)))
        engine, _ = system()
        for key in subsets():
            active = [requests[i] for i in key]
            result = group(active)
            self.assertEqual(heads, [(1, 7, 16) if len(key) == 1 else (7*len(key), 16)])
            self.assertEqual(mixers, [(6, 16)]*len(key))
            self.assertEqual(len({id(tree) for _, tree in result}), len(key))
            for r, reply in zip(active, result, strict=True):
                self.assertTrue(same(refs[r.owner], reply))
                block, parents = proposal(engine, r, 32, True, prepared=reply)
                self.assertTrue(torch.equal(parents, reply[1].parent))
                self.assertTrue(torch.equal(block.tokens[:, 1:], reply[0]))
                if len(key) > 1:
                    self.assertIsNot(r.draft.refiner.tree, reply[1])
            heads.clear()
            mixers.clear()

    @torch.inference_mode()
    def test_departure_refill_and_cross_owner_isolation(self):
        states, requests, group = setup()
        old = group(requests)
        inactive = states[1]
        untouched = [inactive.anchor, inactive.length, *inactive.views, *inactive.raw]
        before = [x.clone() for x in untouched]
        live = [requests[i] for i in (0, 2, 3)]
        for r, n in zip(live, (1, 7, 32), strict=True):
            x = r.draft.embed(r.buffer[0, r.cache.size:r.cache.size+n])[-6:]
            r.draft.append_raw([x, -x], n)
            r.cache.size += n
        for r, reply in zip(live, group(live), strict=True):
            d = r.draft
            self.assertEqual(d.cursor, r.cache.size)
            self.assertTrue(same(reply, (d.propose(r.buffer, d.cursor)[0].ids, d.refiner.tree)))
        for a, b in zip(before, untouched, strict=True):
            self.assertTrue(torch.equal(a, b))
        r = requests[1]
        x = inactive.embed(r.buffer[:, :2])
        inactive.begin(r.buffer, NS(hidden_states=(None, x, -x)), None, 2)
        r.cache.size = 2
        refilled = group(requests)
        self.assertFalse(same(old[1], refilled[1]))
        requests[2].buffer[0, states[2].cursor].add_(5).remainder_(64)
        states[2].raw[0].neg_()
        changed = group(requests)
        self.assertEqual([same(a, b) for a, b in zip(refilled, changed, strict=True)],
                         [True, True, False, True])

    @torch.inference_mode()
    def test_packet_generation_matches_individual_traces(self):
        states, _, group = setup()
        engine, prompts = system()

        def features(ids):
            result = output(ids)
            x = states[0].embed(ids)
            result.hidden_states = (None, x, -x)
            return result

        with patch("test_paired_decode.output", features):
            batch, calls = generate(engine, prompts, states, (32, True), 12, {32}, group=group, audit=True)
            self.assertEqual(calls, len(engine.widths))
            self.assertEqual(len(engine.widths[0]), 3)
            self.assertGreater(calls, 1)
            for prompt, trace in zip(prompts, batch, strict=True):
                single, _ = generate(system()[0], [prompt], states[:1], (32, True), 12, {32}, audit=True)
                self.assertEqual(single, [trace])

    def test_reject_wrong_owner_or_history_before_staging(self):
        states, requests, group = setup()
        for key in ((), (1, 1), (2, 1), (-1,), (4,), (True,)):
            with self.assertRaises(ValueError):
                group.replay(key)
        with self.assertRaises(RuntimeError):
            group.capture()
        with self.assertRaises(ValueError):
            group([NS(owner=0, draft=states[1])])
        requests[3].cache.size += 1
        with self.assertRaises(ValueError):
            group(requests)
        requests[3].cache.size -= 1
        states[3].raw[1] = states[3].raw[1][:-1]
        with self.assertRaises(ValueError):
            group(requests)
        self.assertEqual(states[0].length.item(), 6)
        self.assertFalse(states[0].views[0].any())

    def test_reject_aliases_and_changed_controls(self):
        states, _, _ = setup()
        for attr in ("views", "anchor", "length", "refiner"):
            previous = getattr(states[1], attr)
            setattr(states[1], attr, getattr(states[0], attr))
            with self.assertRaises(ValueError):
                GroupedCompact(states, fixed=False)
            setattr(states[1], attr, previous)
        states[0].refiner.rows = 15
        with self.assertRaises(ValueError):
            GroupedCompact(states, fixed=False)
        states[0].refiner.rows = 31
        states[0].head.weight.requires_grad_(True)
        with self.assertRaises(ValueError):
            GroupedCompact(states, fixed=False)
