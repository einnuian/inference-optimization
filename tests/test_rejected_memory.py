"""Read the discarded suffix once, holding the corrected anchor and candidate IDs fixed."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from training.reuse import rejected_memory as mem
from training.reuse.best import reference
from training.reuse.fork import progress_on_reference


class TestMemory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def signals(self, n):
        return mem.Signals(
            torch.randn(11, 16, 16),
            torch.randn(2, 11, 11),
            torch.randn(2, 11, 11, 16),
            torch.arange(11) < n,
        )

    def test_only_disagreements_with_another_round_contribute(self):
        answer = list(range(1, 31))
        chain = torch.full((len(answer) - 1, 11), 99)
        # Eleven matches followed by one bonus. The next step accepts two, then corrects.
        chain[0] = torch.arange(2, 13)
        chain[12, :2] = torch.tensor([14, 15])
        chain[15, :10] = torch.arange(17, 27)
        corrections = [(i, x.tolist()) for i, x in mem.forks(chain, answer)]
        self.assertEqual(corrections, [(15, [99] * 9), (26, [99]), (27, [99] * 11), (28, [99] * 11)])
        with self.assertRaises(ValueError):
            list(mem.forks(chain[:-1], answer))

    def test_equivalent_to_attending_before_the_projection(self):
        query = torch.randn(11, 12)
        states = torch.randn(7, 12)
        head = torch.randn(11, 16, 12)
        sim, values = mem.project(query, states, head)
        x = self.signals(7)
        x.similarity[1], x.projected[1] = sim, values
        x.projected[1, :, 7:, :] = 1000
        x.similarity[1, :, 7:] = 1000
        theta = torch.tensor([0.3, 0.4, 0.23, 0.38])
        logits = 8 * theta[3] * (F.normalize(query) @ F.normalize(states).T)
        dist = (torch.arange(11)[:, None] - torch.arange(7)).abs()
        weights = (logits - F.softplus(theta[2]) * dist).softmax(-1)
        hidden = weights @ states
        expected = torch.einsum("th,tkh->tk", hidden, head)
        self.assertTrue(
            torch.allclose(
                mem.residual(mem.stack([x]), "rejected", theta)[0], expected, rtol=1e-5, atol=1e-5
            )
        )

    def test_reversed_keys_hold_values_fixed_and_position_ignores_keys(self):
        x = self.signals(4)
        theta = torch.tensor([0.1, 0.9, 0.1, 0.2])
        old = mem.stack([x])
        reversed_keys = mem.score(old, "reverse_keys", theta)
        position = mem.score(old, "position", theta[:3])
        kept = mem.score(old, "committed", theta)
        x.similarity[1, :, :4] = x.similarity[1, :, :4].flip(1)
        new = mem.stack([x])
        torch.testing.assert_close(mem.score(new, "rejected", theta), reversed_keys)
        torch.testing.assert_close(mem.score(new, "committed", theta), kept)
        torch.testing.assert_close(mem.score(new, "position", theta[:3]), position)
        self.assertFalse(torch.equal(reversed_keys, mem.score(old, "rejected", theta)))
        self.assertTrue(torch.equal(mem.score(old, "current", torch.zeros(1)), old.base))
        self.assertTrue(torch.equal(mem.score(old, "rejected", torch.zeros(4)), old.base))
        self.assertTrue(torch.equal(mem.score(old, "half"), old.base / 2))

    def test_training_stops_at_first_missing_label_and_scoring_keeps_the_same_events(self):
        with self.assertRaises(ValueError):
            mem.fit([])
        data = [
            mem.Case(i, 1, self.signals(i % 11 + 1), torch.tensor([1, 2, -1] + [1] * 8), 11)
            for i in range(1, 31)
        ]
        fit, test = data[:10], data[10:]
        params, n = mem.fit(fit)
        self.assertEqual(n, 20)
        for c in fit:
            c.labels[3:] = 9
        other, _ = mem.fit(fit)
        torch.testing.assert_close(params, other, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            mem.fit(data)
        with self.assertRaises(ValueError):
            list(mem.evaluate(data, params))
        with self.assertRaises(ValueError):
            list(mem.evaluate(test + test[:1], params))
        results = list(mem.evaluate(test, params))
        self.assertEqual(len(results), 2 * 20 * 7)
        self.assertTrue(all(row["corrections"] == 1 for row in results))
        for item in test:
            for nodes in [15, 31]:
                rows = {
                    r["rule"]: r for r in results if r["prompt"] == item.prompt and r["nodes"] == nodes
                }
                baseline = rows["position"]["returned"]
                for mode, row in rows.items():
                    self.assertEqual(
                        row["returned"] - baseline, row["gain_vs_position"] - row["cost_vs_position"]
                    )
                tree = reference(item.signals.base[None].log_softmax(-1), nodes)
                expected = progress_on_reference(tree, item.labels[None], torch.tensor([item.room]))
                self.assertEqual(int(expected), rows["plain"]["returned"])

    def test_equal_positional_prior_can_recover_a_planted_content_signal(self):
        # Make the correct lane depend on the key. Reading by offset alone gives both tokens equal weight.
        events = []
        for i in range(1, 31):
            x = self.signals(2)
            x.base.zero_()
            x.similarity.zero_()
            x.projected.zero_()
            x.similarity[1, 0, i % 2] = 1.0
            for key in range(2):
                x.projected[1, 0, key, key + 1] = 4.0
            events.append(mem.Case(i, 1, x, torch.tensor([i % 2 + 1] + [-1] * 10), 11))
        params, n = mem.fit(events[:10])
        self.assertEqual(n, 10)
        x = mem.stack([r.signals for r in events[10:]])
        y = torch.tensor([int(r.labels[0]) for r in events[10:]])

        def correct(mode):
            return int((mem.score(x, mode, params[mode])[:, 0, 0].argmax(-1) == y).sum())

        self.assertEqual(correct("rejected"), 20)
        self.assertEqual(correct("position"), 10)
        self.assertEqual(correct("committed"), 0)

    def test_batch_job_runs_the_memory_study(self):
        source = Path(mem.__file__).with_suffix(".sbatch").read_text()
        entries = [line for line in source.splitlines() if line.startswith("exec ")]
        self.assertEqual(len(entries), 1)
        self.assertIn("-m training.reuse.rejected_memory ", entries[0])
        self.assertIn("--transfer ", entries[0])

    @unittest.skipUnless(find_spec("transformers"), "Requires the Qwen3 model")
    def test_rejected_suffix_equals_separate_qwen_pass_and_future_tokens_never_change_signals(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        c = Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        c._attn_implementation = "sdpa"
        net = Qwen3ForCausalLM(c).eval().requires_grad_(False)
        seq = torch.arange(25)[None]
        out = net.model(input_ids=seq, use_cache=True)
        cache = out.past_key_values
        orig = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
        bad = torch.tensor([30, 2, 19, 10])
        expected = net.model(input_ids=torch.cat([seq[0, :13], bad])[None], use_cache=False)
        actual = mem.rejected_states(net, cache, 13, bad)
        from training.reuse.offpath import reconstruct

        projected = reconstruct(net, cache, 13, bad, choose=lambda rows: rows)
        torch.testing.assert_close(projected, net.get_output_embeddings()(actual))
        torch.testing.assert_close(actual, expected.last_hidden_state[0, 13:])
        self.assertEqual(cache.get_seq_length(), 25)
        for layer, (k, v) in zip(cache.layers, orig, strict=True):
            self.assertTrue(torch.equal(layer.keys, k))
            self.assertTrue(torch.equal(layer.values, v))
        head = NS(
            markov_head_type="vanilla",
            markov_w1=nn.Embedding(32, 8),
            markov_w2=nn.Linear(8, 32, bias=False),
        )
        head.compute_step_bias = lambda ids, _: head.markov_w2(head.markov_w1(ids))
        draft = NS(
            target_layer_ids=[0],
            markov_head=head,
            mask_token_id=31,
            compute_logits=net.get_output_embeddings(),
            embed_tokens=net.get_input_embeddings(),
            _forward_backbone=lambda **kw: kw["noise_embedding"],
        )
        prompt, answer = seq[0, :12].tolist(), seq[0, 12:].tolist()
        first = mem.collect(net, draft, prompt, answer, 1)[0]
        k = first.start + 1
        other = mem.collect(net, draft, prompt, answer[:k] + [(v + 7) % 32 for v in answer[k:]], 1)[0]
        self.assertEqual(first.start, other.start)
        for name, v in vars(first.signals).items():
            self.assertTrue(torch.equal(v, getattr(other.signals, name)), name)
        self.assertFalse(torch.equal(first.labels, other.labels))

    def test_only_finite_matching_memory_prefixes_enter_a_fit(self):
        for n in (0, 4, 7, 9, 11):
            x = self.signals(n)
            if n == 4:
                x.available[1] = False
            if n == 7:
                x.base[0, 0, 0] = torch.nan
            if n == 9:
                x.projected = x.projected[:1]
            if n == 11:
                x.available = x.available.long()
            with self.assertRaises(ValueError):
                mem.stack([x])

    def test_paired_resampling_keeps_same_corrections_and_two_prompts_per_benchmark(self):
        rows = []
        for i in range(11, 31):
            count = 1 + (i - 11) % 10
            for n in [15, 31]:
                for rule in [*mem.FIXED, *mem.FITTED]:
                    qty = count + (int(rule == "rejected") * int(count == 1))
                    rows.append(dict(nodes=n, rule=rule, prompt=i, corrections=count, returned=qty))
        tests = list(mem.paired(rows))
        self.assertEqual(len(tests), 12)
        for r in tests:
            self.assertEqual(r["valid_draws"], 10000)
            self.assertEqual(r["rejected"], 112)
            self.assertEqual(r["reference"], 110)
            self.assertEqual(r["prompts_better"], 2)
            for f in ("low", "high", "extra_tokens_per_correction"):
                self.assertAlmostEqual(r[f], 2 / 110)
        with self.assertRaises(ValueError):
            list(mem.paired(rows[:-1]))
        rows[-1]["corrections"] -= 1
        with self.assertRaises(ValueError):
            list(mem.paired(rows))
