"""Keep projection arithmetic distinct from independent decoding outcomes."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import torch

from test_draft_replay import select
from test_graphdraft import Toy
from training.reuse.graphdraft import GraphDraft
from training.reuse.group_parity import Observe, compare
from training.reuse.slot_decode import SHORT
from training.reuse.tree import Proposal


def rank(refiner, scores, stash, ids):
    refiner.last_grid = scores.topk(16).indices.sort(-1).values[None], None
    return select(refiner, scores, stash, ids)


class GroupParityTests(TestCase):
    def test_row_counts_and_structure(self):
        scores = torch.rand(15, 41)
        refiner = NS()
        left = rank(refiner, scores, None, None), refiner.tree, refiner.last_grid[0]
        self.assertEqual(compare(scores, scores, left, left)["same_tree"], 1)
        other = deepcopy(left)
        other[1].parent[0, 5] = 0
        shifted = scores.clone()
        shifted[0, scores[0].argmax()] -= 2
        other[2][:, 4] += 1
        stats = compare(scores, shifted, left, other)
        self.assertEqual(stats["same_tree"], 0)
        self.assertEqual(stats["same_ids"], 1)
        self.assertEqual(stats["same_first_choice"], 14)
        self.assertEqual(stats["same_top16_rows"], 14)
        self.assertEqual(stats["different"], 1)
        shifted[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            compare(scores, shifted, left, other)

    @mock.patch.object(Proposal, "select", rank)
    @torch.inference_mode()
    def test_projection_at_a_shared_prefix(self):
        torch.manual_seed(42)
        model = Toy().eval().requires_grad_(False)
        target = NS(get_output_embeddings=lambda: model.head, get_input_embeddings=lambda: model.embed_tokens)
        bridge = NS(write_layer=lambda x, ids, i: (x, ids.clone()))
        drafts = [GraphDraft((model, bridge), "dspine", SHORT, target, 96) for _ in range(4)]
        observer = Observe(drafts)
        for owners in ((0, 1, 2, 3), (0, 1, 3), (1, 3), (3,)):
            requests = []
            for j in owners:
                n = 10+j*9
                tokens = torch.randint(0, 40, (1, n+1))
                y = NS(hidden_states=[torch.randn(1, n, 16) for _ in range(4)])
                drafts[j].begin(tokens, y, None, n)
                requests.append(NS(owner=j, draft=drafts[j], cache=NS(get_seq_length=lambda n=n: n),
                                   buffer=tokens))
            original = len(observer.rows)
            result = observer(requests)
            self.assertEqual(len(result), len(owners))
            for j, rec in zip(owners, observer.rows[original:], strict=True):
                self.assertEqual(rec["owner"], j)
                self.assertEqual(rec["prefix"], 10+j*9)
                self.assertEqual(rec["active"], len(owners))
                self.assertEqual(rec["scores"], 15*41)
                self.assertEqual(rec["same_tree"], 1)
        self.assertEqual(len(observer.rows), 10)
        self.assertEqual(observer.calls, 4)
