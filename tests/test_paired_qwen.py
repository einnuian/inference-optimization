"""Compare concurrent, standalone and token-by-token execution on unequal prefixes."""
import unittest

import torch

from test_static_qwen import TinyQwen
from training.reuse.best import reference
from training.reuse.paired_qwen import PairedQwen, layout
from training.reuse.static import ancestry
from training.reuse.tree import TreeQwen


def setup():
    torch.manual_seed(23)
    target = TinyQwen().eval()
    paired = PairedQwen(target, 128, fixed=False)
    base = [TreeQwen(target, 128, fixed=False) for _ in range(2)]
    starts = (8, 21)
    for i, n in enumerate(starts):
        tokens = torch.randint(40, (1, n))
        for net in (paired.banks[i], base[i]):
            net.step(tokens, torch.arange(n))
    return paired, base, starts


def draft(width):
    n = width-1
    tree = reference(torch.randn(1, 15, 16, 16).log_softmax(-1), n)
    return torch.randint(40, (1, width)), tree


class PairTests(unittest.TestCase):
    def same(self, left, right, *, exact=False):
        for x, y in zip([left.logits, *left.hidden_states], [right.logits, *right.hidden_states], strict=True):
            torch.testing.assert_close(x, y, rtol=0 if exact else 2e-5, atol=0 if exact else 2e-6)

    @torch.inference_mode()
    def test_different_positions_and_attention_paths_match_standalone(self):
        pair, base, starts = setup()
        for sizes in ((1, 1), (16, 16), (32, 32), (16, 48), (48, 16)):
            blocks, expected = [], []
            for i, n in enumerate(sizes):
                if n <= 16 and sizes[0] == sizes[1]:
                    ids, tree = torch.randint(40, (1, n)), None
                    out = base[i].step(ids, torch.arange(starts[i], starts[i]+n))
                else:
                    ids, tree = draft(n)
                    out = base[i].tree_step(ids, torch.arange(starts[i], starts[i]+n),
                                            tree.depth, tree.visible)
                blocks.append(pair.block(i, ids, starts[i], tree))
                expected.append(out)
            outputs = pair.verify(blocks)
            for i in range(2):
                self.same(expected[i], outputs[i])
                a = slice(starts[i], starts[i]+sizes[i])
                torch.testing.assert_close(pair.banks[i].storage[..., a, :],
                                           base[i].storage[..., a, :], atol=2e-6, rtol=2e-5)
            # A request may outlive its peer, even in bank 1.
            for b, out in zip(blocks, expected):
                self.same(pair.verify([b])[0], out)

    @torch.inference_mode()
    def test_changing_one_prefix_cannot_affect_the_other(self):
        pair, _, starts = setup()
        a, b = [draft(32) for _ in range(2)]
        first = pair.block(0, a[0], starts[0], a[1])
        second = pair.block(1, b[0], starts[1], b[1])
        out, _ = pair.verify([first, second])
        saved = pair.banks[0].storage.clone()
        pair.banks[1].storage.normal_(mean=10, std=5)
        c = draft(32)
        changed = pair.block(1, c[0], 42, c[1])
        again, _ = pair.verify([first, changed])
        self.same(out, again, exact=True)
        self.assertTrue(torch.equal(saved, pair.banks[0].storage))
        self.assertFalse(torch.equal(saved, pair.banks[1].storage))

    @torch.inference_mode()
    def test_routes_and_serial_logits_for_all_rows(self):
        pair, base, starts = setup()
        values = [draft(32) for _ in range(2)]
        blocks = [pair.block(i, v, starts[i], t) for i, (v, t) in enumerate(values)]
        outs = pair.verify(blocks)
        for i, block in enumerate(blocks):
            pos, _, _, route = layout(pair.banks[i], block, True)
            _, _, _, mask = layout(pair.banks[i], block, False)
            self.assertTrue(torch.equal(route, ancestry(block.slots, mask)))
            for j in range(32):
                selected = mask[j].index_select(0, block.slots).nonzero().flatten()
                start = starts[i]
                for k, row in enumerate(selected.tolist()):
                    y = base[i].step(block.tokens[:, row:row+1], torch.tensor([start+k]))
                self.assertEqual(pos[j].item(), start+len(selected)-1)
                torch.testing.assert_close(y.logits[:, 0], outs[i].logits[:, j], atol=2e-6, rtol=2e-5)

    @torch.inference_mode()
    def test_distinct_caches_and_valid_offsets_required(self):
        pair, _, _ = setup()
        x, tree = draft(64)
        first = pair.block(0, x, 1, tree)
        last = pair.block(1, x, 64, tree)
        for blocks in ([], [first, last], [first, first]):
            with self.assertRaises(ValueError):
                pair.verify(blocks)
        with self.assertRaises(ValueError):
            first.copy_from(last)
        for arguments in [(2, x, 1, tree), (0, x, 65, tree), (1, x, 0, tree),
                          (0, x.int(), 2, tree), (0, x, 1, None), (0, x[:, :32], 3, tree)]:
            with self.assertRaises(ValueError):
                pair.block(*arguments)
        with self.assertRaises(ValueError):
            pair.capture([first])
        with self.assertRaises(ValueError):
            PairedQwen(pair.target, fixed=True)
