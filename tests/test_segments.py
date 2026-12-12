from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.controlled import require_ordered_verifier
from training.reuse.fork import pack
from training.reuse.graphdraft import pattern_for
from training.reuse.joint import segment_groups
from training.reuse.tree import segments, copy_segments, accepted_view


def unpack(t, i):
    values = {()}
    for j in range(t.lane.size(1)):
        path = tuple(t.lane[i, t.visible[i, j]].tolist())
        assert path[:-1] in values and path not in values
        values.add(path)
    return values


class Segments(unittest.TestCase):
    def test_same_prefix_set_and_at_most_one_side_run(self):
        torch.manual_seed(21)
        batch = torch.randn(12, 15, 16, 16)
        batch[0].zero_()
        for k in (1, 2):
            original = pack(batch, alternatives=k)
            ordered = pack(batch, alternatives=k, path_order=True)
            for i in range(len(batch)):
                self.assertSetEqual(unpack(original, i), unpack(ordered, i))
                for j in range(15):
                    indices = [0]+(ordered.visible[i, j].nonzero().view(-1)+1).tolist()
                    pieces = segments(indices)
                    x = torch.arange(16)[None]
                    self.assertEqual(accepted_view(x, pieces).flatten().tolist(), indices)
                    parent = int(ordered.parent[i, j])
                    self.assertEqual(parent, indices[-2])

    def test_overlapping_subranges_and_history(self):
        torch.manual_seed(7)
        initial = torch.randn(3, 2, 1, 4, 48, 16)
        a = torch.randn(1, 16, 32)
        for start in (1, 7, 32):
            for first in range(1, 17):
                for src in range(first, 17):
                    rows = [*range(first), *range(src, 16)]
                    last = start+len(rows)
                    idx = torch.tensor(rows)
                    ref = initial.clone()
                    ref[..., start:last, :] = initial.index_select(-2, start+idx)
                    actual = initial.clone()
                    pieces = segments(rows)
                    copy_segments(actual, start, pieces)
                    self.assertTrue(torch.equal(actual, ref))
                    self.assertTrue(torch.equal(accepted_view(a, pieces), a.index_select(1, idx)))
        for bad in ([], [1], [0, 0, 2], [0, 1, 4, 6]):
            with self.assertRaises(ValueError):
                segments(bad)

    def test_interleaved_checked_control_group(self):
        opts = NS(joint=True, segments=True, lengths=False, wide=False)
        require_ordered_verifier(opts)
        self.assertTrue(opts.uniform_norm and opts.uniform_silu and opts.ordered and opts.check_order)
        opts.joint = False
        with self.assertRaises(ValueError):
            require_ordered_verifier(opts)
        for key, policies in segment_groups():
            for name in policies:
                if name.startswith("graph-"):
                    view = pattern_for(key, name, "cpu")
                    self.assertTrue(view.any(-1).all())
