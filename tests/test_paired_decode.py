"""Exercise two decode cursors with a known next token and paths containing gaps."""
from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.fork import Packed
from training.reuse.paired_decode import POLICIES, generate
from training.reuse.paired_qwen import PairedQwen
from training.reuse.static import Cursor
from training.reuse.tree import TreeQwen


def output(ids):
    return NS(logits=torch.nn.functional.one_hot((ids+1) % 64, 64),
              hidden_states=(None, ids[:, :, None]))


class Bank:
    make_cache = Cursor
    commit = TreeQwen.commit

    def __init__(self):
        self.all_pos = torch.arange(128)
        self.storage = torch.full((1, 128, 1), -1, dtype=torch.long)

    def __call__(self, ids, positions, cursor, *args, **kwargs):
        cursor.size = ids.size(1)
        self.storage[0, :cursor.size, 0] = ids[0]
        return output(ids)


class Engine:
    block = PairedQwen.block
    capacity = 128

    def __init__(self):
        self.banks = [Bank(), Bank()]
        self.widths = []

    def verify(self, blocks):
        self.widths.append(tuple(x.key for x in blocks))
        for b in blocks:
            bank = self.banks[b.owner]
            position = int(b.slots[0])
            previous = int(bank.storage[0, position-1, 0])
            if previous < 0 or (previous+1) % 64 != int(b.tokens[0, 0]):
                raise ValueError("The committed cache has a gap")
            bank.storage[0, b.slots, 0] = b.tokens[0]
        return [output(b.tokens) for b in blocks]


class Script:
    def __init__(self, width):
        self.n = width
        self.model = NS(target_layer_ids=[0])
        self.refiner = NS()

    def begin(self, ids, y, pos, n):
        self.cursor = n
        self.slices = []

    def propose(self, tokens, pos):
        if self.slices:
            features = self.slices.pop()
            if not torch.equal(features[:, :, 0], tokens[:, self.cursor:pos]):
                raise ValueError("Selected features came from a sibling")
        self.cursor = pos
        k = self.n
        if k == 15:
            ids = tokens[:, pos:pos+1]+torch.arange(1, k+1)
        else:
            # In a breadth-first binary tree the second child always matches.
            parents = torch.arange(k)//2
            depth = torch.zeros(k+1, dtype=torch.long)
            visible = torch.eye(k+1, dtype=torch.bool)
            for i, p in enumerate(parents, 1):
                depth[i] = depth[p]+1
                visible[i] |= visible[p]
            self.refiner.tree = Packed(parents[None]*0, depth[None, 1:],
                                        visible[None, 1:, 1:], parents[None])
            ids = tokens[:, pos:pos+1]+depth[None, 1:]
            ids[:, ::2] += 1
        return NS(ids=ids), False


def run(policy, joint, cap=35, end=32, prompts=None, finished=None):
    engine = Engine()
    prompts = prompts or [torch.tensor([[2, 30]]), torch.tensor([[6, 8, 1]])]
    k = 15 if policy == "chain" else (63 if policy in ("clipped", "expand") else 31)
    drafts = [None, None] if policy == "serial" else [Script(k), Script(k)]
    pair, calls = generate(engine, prompts, drafts, policy, cap, {end}, joint=joint, audit=True,
                           finished=finished)
    return pair, calls, engine.widths


class TestPairedDecode(unittest.TestCase):
    def test_answers_and_paths_are_identical_at_both_schedules(self):
        for policy in POLICIES:
            joint, count, widths = run(policy, True)
            separate, other, _ = run(policy, False)
            self.assertEqual(joint, separate)
            self.assertEqual([v[0] for v in joint], [[31, 32], list(range(2, 33))])
            self.assertEqual(count, len(joint[1][1]))
            self.assertEqual(count+1, other)
            self.assertEqual(len(widths[0]), 2)
            self.assertTrue(all(len(t) == 1 and t[0][0] == 1 for t in widths[1:]))

    def test_report_each_ready_owner_once(self):
        for policy in POLICIES:
            for joint in (False, True):
                for limit, stop, order in ((1, 32, [0, 1]), (35, 31, [0, 1]), (35, 32, [0, 1]),
                                           (3, 2, [1, 0]), (35, 2, [1, 0])):
                    ready = []
                    baseline = run(policy, joint, limit, stop)
                    observed = run(policy, joint, limit, stop, finished=ready.append)
                    self.assertEqual(ready, order)
                    self.assertEqual(observed, baseline)

    def test_reclaim_rows_only_after_the_peer_finishes(self):
        fixed, _, _ = run("depth31", True)
        clip, small, widths = run("clipped", True)
        expanded, big, switch = run("expand", True)
        self.assertEqual(fixed, clip)
        self.assertTrue(all(w == 32 for step in widths for _, w, _ in step))
        self.assertEqual(switch[0], widths[0])
        self.assertTrue(all(t[0][1] == 64 for t in switch[1:]))
        self.assertEqual(expanded[1][1][0], clip[1][1][0])
        # Reaching one more token can leave the total unchanged at the cutoff.
        self.assertEqual(big, small)
        fixed, small, _ = run("clipped", True, end=33)
        expanded, big, _ = run("expand", True, end=33)
        self.assertEqual(fixed[1][0], expanded[1][0])
        self.assertEqual(small-big, 1)

    def test_eos_at_prefill_and_cutoff_in_a_branch(self):
        for policy in POLICIES:
            pair, n, _ = run(policy, True, cap=1)
            self.assertEqual(n, 0)
            self.assertEqual(pair, [([31], []), ([2], [])])
            pair, _, widths = run(policy, True, cap=3, end=31)
            self.assertEqual(pair[0], ([31], []))
            self.assertEqual(pair[1][0], [2, 3, 4])
            self.assertTrue(all(len(step) == 1 for step in widths))
            pair, _, widths = run(policy, True, end=31, cap=3,
                                  prompts=[torch.tensor([[1]]), torch.tensor([[5, 30]])])
            self.assertEqual(pair[0][0], [2, 3, 4])
            self.assertEqual(pair[1], ([31], []))
            self.assertTrue(all(step[0][0] == 0 for step in widths))

    def test_shared_draft_and_unregistered_request_rejected(self):
        same = Script(31)
        prompts = [torch.tensor([[1]]), torch.tensor([[2]])]
        for policy, drafts in [("depth31", [same]*2), ("chain", [same, None]),
                               ("serial", [same]*2), ("bad", [None]*2)]:
            with self.assertRaises(ValueError):
                generate(Engine(), prompts, drafts, policy, 12, {10}, joint=True)
        with self.assertRaises(ValueError):
            run("expand", True, cap=127)
