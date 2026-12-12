from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from training.reuse.controlled import require_ordered_verifier
from training.reuse.decode import decode_head
from training.reuse.joint import vocabulary_groups
from training.reuse.mtp_tree import MarkovTree
from training.reuse.narrow import Readout, ranked_columns, variants, winner
from training.reuse.vocabulary import history, top16


class TestReadout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261212)
        torch.set_num_threads(1)
        self.head = torch.randn(1001, 16)
        self.order = torch.randperm(1001)
        self.x = torch.randn(1, 11, 16)
        first = nn.Embedding(1001, 8).requires_grad_(False)
        second = nn.Linear(8, 1001, bias=False).requires_grad_(False)
        self.markov = NS(
            markov_head_type="vanilla",
            markov_w1=first,
            markov_w2=second,
            compute_step_bias=lambda x, h: second(first(x)),
        )
        self.seq = torch.randint(0, 1001, (918,))
        self.prefill = torch.randn(1, 14, 1001)
        self.accepted = torch.randn(62, 1001)

    def test_only_valid_rows_and_no_memory_across_requests(self):
        for mode in ("fixed", "context", "verified"):
            rd = Readout(self.head, self.order, 82, mode)
            for n in (820, 12):
                rd.reset(self.prefill)
                for start in range(0, 62, 11):
                    rd.accept(self.accepted[start : start + 11])
                pos = n + 62
                rd.prefix(self.seq[None], pos)
                base, ids, _ = rd.project(self.x)
                prior = torch.cat([self.prefill[0, -1:], self.accepted]).topk(16).indices
                tokens, top = history(self.seq, n, prior, pos)
                expected = [self.order[:82]]
                if mode != "fixed":
                    expected.append(tokens)
                if mode == "verified":
                    expected.append(top)
                expected = torch.cat(expected).unique()
                self.assertEqual(rd.audit()["rows"], len(expected))
                valid = base[0, 0].isfinite()
                self.assertTrue(torch.equal(ids[valid].sort().values, expected))
                dense = self.x @ self.head.T
                torch.testing.assert_close(base[:, :, valid], dense[:, :, ids[valid]])

    def test_markov_chain_and_branch_choices(self):
        for mode in ("fixed", "context", "verified"):
            rd = Readout(self.head, self.order, 50, mode, self.markov)
            rd.reset(self.prefill)
            rd.accept(self.accepted[:7])
            rd.prefix(self.seq[None], 57)
            anchor = self.seq[57:58]
            for x in (self.x, self.x * 0):
                guess = rd.dspark(x, anchor)
                dense = x @ self.head.T
                invalid = torch.ones(len(self.head), dtype=torch.bool)
                invalid[rd.last_ids] = False
                dense[:, :, invalid] = -torch.inf
                control = decode_head(NS(markov_head=self.markov), dense, anchor)
                self.assertTrue(torch.equal(control, guess))
                tree = MarkovTree("recursive", 15)
                result = rd.dspark(x, anchor, tree)
                self.assertEqual(result.shape, (1, 15))
                self.assertTrue(torch.equal(tree.grid.chain(), control))
                self.assertTrue((tree.grid.candidates.diff(dim=-1) > 0).all())
                self.assertTrue(tree.grid.scores.isfinite().all())

    def test_candidate_mapping_and_repeated_ids(self):
        rd = Readout(self.head, self.order, 30, "verified")
        rd.reset(self.prefill)
        rd.prefix(torch.full((1, 7), 99), 6)
        refiner = NS(select_candidates=lambda cand, *args: cand)
        out = rd.dspine(self.x[0], None, None, refiner)
        ids = rd.last_ids.unique()
        expected = ids[(self.x[0] @ self.head[ids].T).topk(16).indices].sort(-1).values
        self.assertTrue(torch.equal(out, expected))
        self.assertTrue((out.diff(dim=-1) > 0).all())
        self.assertEqual(winner(torch.tensor([[5.0, 1.0, 5.0]]), torch.tensor([81, 4, 11])).item(), 11)

    def test_equal_cutoff_in_committed_and_discarded_rows(self):
        # Above the boundary are 11 choices. Five places go to the first
        # five vocabulary IDs even when the packed core omits all five.
        rd = Readout(self.head, torch.arange(999, 0, -1), 16, "rejected")
        h = torch.zeros((2, 1001), dtype=torch.bfloat16)
        h[0, 20:31] = 2
        h[1, -15:] = 1
        rd.reset(h[:1][None])
        rd.prefix(self.seq[None], 30)
        rd.project(self.x)
        self.assertTrue(rd.audit(prefill=h[:1][None])["checked_prefill"])
        with self.assertRaisesRegex(ValueError, "differ from replay"):
            rd.audit(prefill=h[1:][None])
        rd.accept(h, h.flip(0))
        expected = top16(h)
        self.assertEqual(expected[0].tolist(), list(range(5)) + list(range(20, 31)))
        self.assertTrue(torch.equal(rd.extra[rd.boundary - 32 : rd.boundary].view(2, 16), expected))
        self.assertTrue(torch.equal(rd.extra[rd.boundary : rd.boundary + 32].view(2, 16), expected.flip(0)))
        rd.accept(h[:1], h[:0])
        self.assertTrue((rd.extra[rd.boundary:] == rd.pad).all())

    def test_global_token_order_controls_both_drafters(self):
        # Force a tie at every position, with low IDs outside the core.
        x = torch.zeros_like(self.x)
        order = torch.arange(1000, 0, -1)
        seq = torch.tensor([list(range(22)) + [20, 4, 1]])
        self.markov.markov_w2.weight.zero_()
        for arm in ("dspark", "dspine"):
            rd = Readout(self.head, order, 16, "context", self.markov)
            rd.reset(self.prefill)
            rd.prefix(seq, seq.size(1) - 1)
            if arm == "dspark":
                tree = MarkovTree("recursive", 15)
                rd.dspark(x, seq[0, -1:], tree)
                got = tree.grid.candidates[0]
                self.assertTrue((tree.grid.chain() == 0).all())
            else:
                refiner = NS(select_candidates=lambda cand, *args: cand)
                got = rd.dspine(x[0], None, None, refiner)
            self.assertTrue(torch.equal(got, torch.arange(16).expand_as(got)))

    def test_fixed_size_selection_matches_sorted_reference(self):
        # Different magnitudes, tie counts, noncontiguous inputs and large IDs.
        ids = torch.randperm(160000)[:1001]
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(5, 1001, 7).transpose(1, 2).round().to(dtype)
            x[..., :3] = -torch.inf
            picked = ranked_columns(x, ids)
            sorted_ids, columns = ids.sort()
            expected = sorted_ids[top16(x.index_select(-1, columns))]
            self.assertTrue(torch.equal(ids[picked].sort(-1).values, expected))
        for bad in (ids.float(), ids[:9], ids[None]):
            with self.assertRaises(ValueError):
                ranked_columns(x, bad)

    def test_registry_and_error_conditions(self):
        args = NS(
            joint=True,
            vocabulary=True,
            node_sweep=False,
            mtp=False,
            depth_sweep=False,
            lengths=False,
            wide=False,
        )
        require_ordered_verifier(args)
        self.assertTrue(args.check_order and args.segments and args.ordered and args.uniform_norm)
        for key in ("node_sweep", "mtp", "depth_sweep"):
            with self.assertRaises(ValueError):
                require_ordered_verifier(NS(**{**vars(args), key: True}))
        for name, policies in vocabulary_groups():
            self.assertEqual(len(policies), len(set(policies)))
            for policy, (control, _, _) in variants(name).items():
                self.assertIn(policy, policies)
                self.assertIn(control, policies)
        for ids in (torch.arange(11), torch.zeros(64, dtype=torch.long), torch.arange(1005)):
            with self.assertRaises(ValueError):
                Readout(self.head, ids, 50, "fixed")
