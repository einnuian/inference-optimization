"""Follow the verified Qwen path through reused score buffers and new requests."""
from types import SimpleNamespace as NS
from unittest import TestCase

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from training.reuse.compact import Config
from training.reuse.decode import generate
from training.reuse.score_graph import EagerScores, GraphScores, TreeScores
from training.reuse.score_memory import ScoreMemory
from training.reuse.tree import TreeQwen


class CPUQwen(TreeQwen):
    def verify_tree(self, ids, tree, cache, *, shared=False):
        return super().verify_tree(ids, tree, cache, shared=False)


class GraphTests(TestCase):
    def setUp(self):
        torch.manual_seed(93)
        self.c = Config(target=32, vocab=64, taps=(0, 1), window=4, width=16, rank=8,
                        ffn=32, heads=2, layers=1)
        self.m = ScoreMemory("scores", self.c).eval().requires_grad_(False)
        self.m.gate.weight.normal_()
        self.m.final.weight.uniform_(.2, 1.5)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=4, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8, attention_bias=False)
        self.net = Qwen3ForCausalLM(config).eval().requires_grad_(False)
        self.decoder = CPUQwen(self.net, capacity=96, fixed=False)

    @torch.inference_mode()
    def test_live_generation_on_qwen_with_short_and_long_prompts(self):
        decoder, m = self.decoder, self.m
        chain = GraphScores(m, decoder, cached=True)
        tree = TreeScores(m, decoder, 31, cached=True, projection=chain.cache)
        self.assertIs(chain.cache.weight, tree.cache.weight)
        self.assertIsNot(chain.cache.scores, tree.cache.scores)
        eager = EagerScores(m, self.net)
        for n in (2, 7, 1):
            prompt = torch.randint(self.c.vocab, (1, n))
            serial, _ = generate(decoder, prompt, None, 13, set())
            for draft in (chain, eager, tree):
                if draft is tree:
                    ids, rounds = draft.generate_tree(decoder, prompt, 13, set(), audit=True)
                else:
                    ids, rounds = generate(self.net if draft is eager else decoder,
                                           prompt, draft, 13, set(), audit=True)
                self.assertEqual(ids, serial)
                self.assertGreater(len(rounds), 1)
                confirmed = torch.cat([prompt[0], torch.tensor(ids)])[:draft.committed]
                expected = self.net.model(confirmed[None], use_cache=False, output_hidden_states=True)
                for layer, h in zip((1, 2, -1), draft.raw, strict=True):
                    torch.testing.assert_close(h, expected.hidden_states[layer][0, -4:],
                                               atol=2e-5, rtol=1e-4)

    @torch.inference_mode()
    def test_only_selected_rows_survive_reused_verifier_outputs(self):
        draft = TreeScores(self.m, self.decoder, 15, cached=True)
        prompt = torch.tensor([[1, 3]])
        y = self.net(prompt, output_hidden_states=True, logits_to_keep=1)
        draft.begin(None, y, None, 2)
        x = [torch.randn(1, 7, 32) for _ in range(5)]
        scores = self.net.get_output_embeddings()(x[-1])
        which = [0, 3, 6]
        draft.collect_path(NS(hidden_states=x, logits=scores), 3, lambda t: t[:, which])
        truth = torch.cat((y.hidden_states[-1][0, -1:], x[-1][0, which]))
        for a in x:
            a.fill_(float("nan"))
        scores.fill_(float("nan"))
        torch.testing.assert_close(draft.raw[-1], truth)
        cache = draft.cache
        ordered = cache.scores[cache.order.argsort()]
        torch.testing.assert_close(ordered, self.net.get_output_embeddings()(truth))
        self.assertEqual(draft.committed, 5)
        with self.assertRaises(ValueError):
            draft.collect(NS(hidden_states=x[:3]), 1)
        with self.assertRaises(ValueError):
            GraphScores(ScoreMemory("separate", self.c).eval(), self.decoder,
                        cached=True, projection=cache)
