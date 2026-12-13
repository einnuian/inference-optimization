"""Audit every output row, parent and visible ancestor against explicit token paths."""
import random
from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.best import reference
from training.reuse.copy_tree import alternatives
from training.reuse.history_graph import Layout, rewrite
from training.reuse.tree import TreeDraft, audit_tree, follow


def packed(nodes, device="cpu"):
    indices = {v: i for i, v in enumerate(nodes, 1)}
    def tensor(values):
        return torch.tensor([values], device=device)
    ids = tensor([v[-1] for v in nodes])
    depth = tensor([len(v) for v in nodes])
    parent = tensor([indices.get(v[:-1], 0) for v in nodes])
    visible = tensor([[v[:len(u)] == u for u in nodes] for v in nodes])
    return ids, Layout(parent, depth, visible)


def recover(ids, tree):
    nodes = [()]
    for i, token in zip(tree.parent[0].tolist(), ids[0].tolist()):
        nodes.append(nodes[i]+(token,))
    return tuple(nodes[1:])


def examples():
    randomizer = random.Random(796)
    for width in (15, 31):
        src = ((3,), (2,), (3, 6), (8,), (7,), (2, 7), (2, 7, 3))
        src += tuple((17+i,) for i in range(width-len(src)))
        # Empty match, repeated suffix, new branch, existing path and one remaining token.
        for seq in ([4], [4, 4], [9, 9, 9, 9, 9], [2, 3, 6, 9, 8, 2, 4, 5, 2],
                    [5, 2, 7, 3, 5], [1, 4, 2, 4, 8, 4], [8, 1, 8, 2, 8, 3, 8]):
            yield src, seq, 7
        for d in (7, 11, 15):
            chain = tuple((1,)*i for i in range(1, d+1))
            yield chain + tuple((20+i,) for i in range(width-d)), [1]*15, d
            for j in range(27):
                candidates, seen = [], {()}
                while len(candidates) < width:
                    parent = randomizer.choice([()] + [v for v in candidates if len(v) < d])
                    node = parent+(randomizer.randrange(6),)
                    if node not in seen:
                        candidates.append(node)
                        seen.add(node)
                length = [2, 5, 7, 8, 9, 32, 150, 723, 2304][j%9]
                yield tuple(candidates), [randomizer.randrange(6) for _ in range(length)], d


def parity(device):
    total = 0
    rewrites = 0
    for nodes, seq, depth in examples():
        ids, tree = packed(nodes, device)
        expected = alternatives(nodes, seq, depth=depth)
        buffer = ids.new_full((2304,), 777)
        buffer[:len(seq)] = ids.new_tensor(seq)
        for key in ("branch", "suffix"):
            out, layout = rewrite(buffer, ids.new_tensor([len(seq)]), ids, tree, depth, key == "branch")
            gold, checked = packed(expected[key], device)
            for got, want in zip((out, *layout), (gold, *checked)):
                if not torch.equal(got, want):
                    raise AssertionError((key, depth, len(seq), nodes, expected[key], recover(out, layout)))
            total += 1
            rewrites += int(expected[key] != nodes)
    return total, rewrites


class HistoryGraphTests(unittest.TestCase):
    def test_verifier_follows_the_rewritten_rows(self):
        # Qwen must see the committed anchor and only the rewritten paths.
        # Force an early stop along a branch absent from the original tree.
        source = tuple((i+10,) for i in range(15))
        guesses, initial = packed(source)
        class Model:
            def make_cache(self):
                return NS(get_seq_length=lambda: 4)

            def __call__(self, tokens, *args, **kwargs):
                return NS(logits=torch.nn.functional.one_hot(torch.tensor([[5]]), 30))

            def verify_tree(self, submitted, layout, cache, *, shared):
                self.submitted = submitted
                self.layout = layout
                top = torch.tensor([[2, 3]+[0]*14])
                return NS(logits=torch.nn.functional.one_hot(top, 30))
        def inject(prefix, ids, layout):
            self.assertEqual(prefix.tolist(), [5, 2, 3, 4, 5])
            return rewrite(prefix, ids.new_tensor([5]), ids, layout, 7, True)
        draft = NS(begin=lambda *args: None, propose=lambda *args: (NS(ids=guesses), False),
                   refiner=NS(tree=initial), policy="test-shared", rewrite_tree=inject)
        target = Model()
        result, events = TreeDraft.generate_tree(draft, target, torch.tensor([[5, 2, 3, 4]]),
                                                 8, {3}, audit=True)
        self.assertEqual(result, [5, 2, 3])
        self.assertEqual(events[0][1:3], [2, 2])
        self.assertEqual(target.submitted[0, :3].tolist(), [5, 2, 3])
        self.assertEqual(target.layout.parent[0, :2].tolist(), [0, 1])
        audit_tree(events, result, {3}, 8)

    def test_every_row_and_candidate(self):
        n, rewrites = parity("cpu")
        self.assertGreater(n, 320)
        self.assertGreater(rewrites, 140)

    def test_capture_ignores_stale_tokens_and_preserves_acceptance(self):
        torch.manual_seed(84)
        scores = torch.randn(1, 7, 16, 16)
        candidates = torch.arange(112).reshape(1, 7, 16)
        tree = reference(scores.log_softmax(-1), 31)
        ids = tree.tokens(candidates)
        history = [6, 99, 511, 512, 8, 6]
        buffer = ids.new_tensor(history + [77]*32)
        def advance():
            return rewrite(buffer, ids.new_tensor([len(history)]), ids, tree, 7, True)
        old = advance()
        buffer[len(history):] = 6
        out, result = advance()
        for a, b in zip((out, *result), (old[0], *old[1])):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(recover(out, result), alternatives(recover(ids, tree), history)["branch"])
        self.assertEqual(follow(out[0].tolist(), result.parent[0].tolist(), [99, 511, 512]+[18]*29,
                                {511}, 10), ([0, 1], 2, [99, 511]))
        with self.assertRaises(ValueError):
            rewrite(buffer, ids.new_tensor([1]), ids[:, :8], tree, 7, True)
