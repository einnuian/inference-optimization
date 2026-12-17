"""One discarded input gives either its draft ID or Qwen's next-token ID."""
from importlib.util import find_spec
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from training.reuse.controlled import require_ordered_verifier
from training.reuse.decode import Block, generate
from training.reuse.joint import history_groups
from training.reuse.narrow import ID_STUDY, SINGLE_IDS, Readout, projection, suffix_variants
from training.reuse.offpath import reconstruct
from training.reuse.one_round import ranked, walk
from test_greedy_reuse import Cache, MiniTarget


class TestSuffixIds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_live_slices_match_the_recorded_verification(self):
        # Row zero predicts the first guess. After a full match no suffix survives.
        prefix = torch.tensor([[3, 4]])
        for cut in (0, 1, 7, 11, 14, 15):
            saved = []
            def propose(tokens, start):
                correct = (tokens[0, start] + torch.arange(1, 16)) % 5
                correct[cut:] = (correct[cut:]+2) % 5
                return Block(correct[None], None), False
            def remember(a, b):
                saved.append((a.tolist(), b.tolist()))
            draft = NS(begin=lambda *args: None, propose=propose, update=lambda *args: None,
                       save_discarded=remember)
            with patch.dict(sys.modules, {"transformers": NS(DynamicCache=Cache)}):
                ans, events = generate(MiniTarget(), prefix, draft, 36, set(), audit=True)
                self.assertEqual(ans, generate(MiniTarget(), prefix, None, 36, set())[0])
                _, short = generate(MiniTarget(), prefix, draft, 2, set(), audit=True)
                self.assertEqual(len(short), 1)
            self.assertEqual(len(saved), len(events)-1)
            for (a, b), (_, hits, n, _, proposal, truth) in zip(saved, events[:-1]):
                self.assertEqual(hits, cut)
                self.assertEqual((a,b), (proposal[n-1:], truth[n:]))
                self.assertEqual(len(a), 15-cut)
                self.assertEqual(b, [(i+1)%5 for i in a])

    def test_equal_buffers_expire_and_do_not_alias_old_graphs(self):
        h = torch.randn(117, 7)
        ref = torch.arange(117)
        for mode in SINGLE_IDS:
            short = Readout(h, ref, 32, mode)
            a, b = torch.arange(51, 66), torch.arange(72, 87)
            short.save_discarded(a, b)
            selected = (a if mode.endswith("proposal") else b).clone()
            a.fill_(0)
            b.fill_(0)
            self.assertEqual(short.extra[short.boundary:].tolist(), [*selected.tolist(), 0])
            self.assertEqual(len(short.extra), 16 + 512 + 512*mode.startswith("verified-"))
            short.save_discarded(a[:0], b[:0])
            self.assertTrue((short.extra[short.boundary:] == short.pad).all())
            short.save_discarded(selected, selected)
            short.reset(torch.randn(1, 1, len(h)))
            self.assertTrue((short.extra[short.boundary:] == short.pad).all())
            for u, v in [(a[:3], b), (ref, ref), (a.float(), b), (a[None], b[None])]:
                with self.assertRaises(ValueError):
                    short.save_discarded(u, v)

    def test_new_ids_can_enter_only_after_rejection(self):
        seq = torch.tensor([50, 51, 52, 53, 38, 39, 40, 41])
        core = torch.arange(16)
        prior = core.repeat(5, 1)
        for mode in ("proposal","verified-proposal","prediction","verified-prediction","rejected"):
            raw = mode.endswith("proposal")
            def branch(start, bad):
                self.assertFalse(raw)
                self.assertNotEqual(bad[0], seq[start])
                picks = core.repeat(len(bad), 1)
                if start == 3:
                    picks[0,0] = 38
                return picks
            def choose(i, keep):
                if i == 1 and not raw:
                    self.assertIn(38, keep)
                    return torch.tensor([38, 2])
                if i <= 1:
                    self.assertNotIn(38, keep)
                return torch.tensor([2, 3])
            row = walk(seq, 2, prior, core, mode, choose, branch)
            self.assertEqual(row["rounds"], 5 if raw else 4)
            self.assertEqual(row["accepted_added"], int(not raw))
            self.assertEqual(row["next_added"], int(not raw))
            self.assertEqual(row["novel"], int(not raw))

    def test_registered_pairs(self):
        setup = dict(history=False, vocabulary=False, joint=True, depth_sweep=False, node_sweep=False,
                     mtp=False, lengths=False, wide=False, suffix_ids=8192)
        for cap in (8192, 32768):
            args = NS(**dict(setup, suffix_ids=cap))
            require_ordered_verifier(args)
            self.assertTrue(args.vocabulary and args.history and args.check_order and args.ordered)
            for key, policies in history_groups(cap):
                table = suffix_variants(key, cap)
                self.assertEqual(len(table), len(ID_STUDY) if key in {"dspark", "dspine"} else 0)
                for p, settings in table.items():
                    self.assertEqual(projection(key, p), settings)
                    self.assertIn(settings[0], policies)
                    self.assertIn(p, policies)
        for options in (dict(vocabulary=True), dict(suffix_ids=64), dict(history=True), dict(joint=False)):
            with self.assertRaises(ValueError):
                require_ordered_verifier(NS(**dict(setup, **options)))

    @unittest.skipUnless(find_spec("transformers"), "Qwen3 integration requires Transformers")
    @torch.inference_mode()
    def test_replay_matches_live_qwen_after_early_rejections(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(1212)
        cfg = Qwen3Config(vocab_size=127, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=8, max_position_embeddings=96)
        cfg._attn_implementation = "sdpa"
        target = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
        prefix = torch.tensor([[12, 53, 40, 94, 28]])
        prompt, cap = prefix.size(1), 23
        answer, _ = generate(target, prefix, None, cap, set())
        seq = torch.cat([prefix[0], torch.tensor(answer)])
        out = target(seq[None], use_cache=True)
        prior = ranked(out.logits[0, prompt-1:-2])
        cache = out.past_key_values
        before = [x.keys.clone() for x in cache.layers]
        core = torch.arange(24)
        scores = torch.randn(cap, 15, cfg.vocab_size)
        for depth in (11,15):
            rejected_lengths = []
            def rejected(start, bad):
                rejected_lengths.append(len(bad))
                return reconstruct(target, cache, start, bad, choose=ranked, depth=depth)
            for mode in ID_STUDY:
                short = Readout(target.lm_head.weight, torch.arange(cfg.vocab_size), len(core), mode)
                live, offline = [], []
                def select(i, keep, log):
                    log.append((i, keep.tolist()))
                    return keep[scores[i,:depth].index_select(-1, keep).argmax(-1)]
                def propose(tokens, start):
                    short.prefix(tokens, start)
                    values, ids, _ = short.project(target.lm_head.weight[:1])
                    keep = ids[values[0].isfinite()].sort().values
                    pred = select(start-prompt, keep, live)
                    return Block(pred[None], None), False
                def update(out, block, guesses, truth, n, committed):
                    short.accept(out.logits[0, :n], out.logits[0, n:])
                draft = NS(begin=lambda t,o,*args: short.reset(o.logits), propose=propose, update=update)
                if mode in SINGLE_IDS:
                    draft.save_discarded = short.save_discarded
                ids, events = generate(target, prefix, draft, cap, set())
                record = walk(seq, prompt, prior, core, mode,
                              lambda i, keep: select(i, keep, offline), rejected)
                self.assertEqual(ids, answer)
                self.assertEqual(live, offline, (mode, depth))
                self.assertEqual(len(events), record["rounds"])
            self.assertIn(depth, rejected_lengths)
        for length, depth in ((0,11),(12,11),(16,15),(11,13)):
            with self.assertRaises(ValueError):
                reconstruct(target, cache, 4, seq[:length], depth=depth)
        for old, layer in zip(before, cache.layers):
            self.assertTrue(torch.equal(old, layer.keys))
