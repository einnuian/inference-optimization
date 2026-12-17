import unittest
import json
from pathlib import Path
import tempfile
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import nn

from training.reserve_b import ReserveB, ReserveConfig, align, stable_shortlist
from training.reserve_rollout import train_cycle, verify
from training.reserve_teacher import QwenBranchTeacher


torch.set_num_threads(1)


def small():
    return ReserveConfig(width=16, ffn=32, target_width=16, n_query=4, n_kv=2, head_dim=4,
                         vocab=25, rank=8, summary=4, shortlist=5, taps=3, window=2,
                         refresh_layers=(0, 1, 2, 3, 4), recurrent_layer=2)


class Cache:
    def __init__(self, pairs):
        self.layers = [SimpleNamespace(keys=k, values=v) for k, v in pairs]

    def crop(self, end):
        for layer in self.layers:
            layer.keys = layer.keys[:, :, :end]
            layer.values = layer.values[:, :, :end]


class Backbone(nn.Module):
    """A small causal fixture with observable native KV and actual-prefix hidden features."""
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.target_width)
        self.layers = nn.ModuleList(nn.Linear(c.target_width, c.target_width) for _ in range(5))
        self.calls = []

    def rotary_emb(self, x, positions):
        f = positions.float().unsqueeze(-1) / torch.tensor([1., 100.], device=x.device)
        a = f.repeat(1, 1, 2)
        return a.cos().to(x.dtype), a.sin().to(x.dtype)

    def forward(self, input_ids, past_key_values, **kwargs):
        self.calls.append(input_ids[0].tolist())
        x = self.emb(input_ids)
        kv = []
        for i, layer in enumerate(self.layers):
            memory = x[:, :, :8].unflatten(-1, (2, 4)).transpose(1, 2)
            previous = None if past_key_values is None else past_key_values.layers[i].keys
            live = memory if previous is None else torch.cat((previous, memory), dim=2)
            kv.append((live, live))
            signal = live.cumsum(2)[:, :, -x.size(1):].transpose(1, 2).flatten(-2)
            x = layer((x + torch.cat((signal, signal), dim=-1) * .01).tanh())
        return SimpleNamespace(last_hidden_state=x, past_key_values=Cache(kv))


class Target(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=c.target_width, num_key_value_heads=c.n_kv,
                                      head_dim=c.head_dim, vocab_size=c.vocab)
        self.model = Backbone(c)
        self.head = nn.Linear(c.target_width, c.vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.emb

    def get_output_embeddings(self):
        return self.head


class ReserveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20)
        self.c = small()
        self.target = Target(self.c)
        self.teacher = QwenBranchTeacher(self.target, self.c)
        self.model = ReserveB(self.c)
        self.rng = torch.Generator().manual_seed(4)

    def test_full_config_count_without_allocating(self):
        with torch.device("meta"):
            full = ReserveB()
        self.assertEqual(sum(p.numel() for p in full.parameters()), 682_827_776 + 4096 * 2048 + 16 * 2048 + 6 * (4096 + 256) + 2 * 2048 + 18)

    def test_ties_and_alignment(self):
        row = torch.tensor([[1., 2., 2., 2., 3.]])
        self.assertEqual(stable_shortlist(row, 3).tolist(), [[1, 2, 4]])
        old = torch.randn(16, 4, requires_grad=True)
        new = align(old, torch.arange(1, 17), torch.arange(9, 25))
        self.assertTrue(torch.equal(new[:8], old[8:]))
        self.assertEqual(int(new[8:].count_nonzero()), 0)
        new[:7].sum().backward()
        self.assertTrue((old.grad[8:15] == 1).all())

    def test_greedy_eos_and_cap(self):
        ids = torch.tensor([1, 2, 3])
        scores = torch.eye(5) * 10
        q = scores[ids]
        for p, eos, cap, expected, accepted, reached, terminal in [
            ([1, 2, 3, 4], {2}, 5, [1, 2], 2, 2, True),
            ([1, 4, 3, 0], {2}, 5, [1, 4], 1, 2, False),
            ([1, 4, 3, 0], {4}, 5, [1, 4], 1, 2, True),
            ([1, 2, 3, 4], set(), 3, [1, 2, 3], 3, 3, True),
            ([1, 2, 3, 4], {4}, 5, [1, 2, 3, 4], 3, 3, True),
        ]:
            out = verify(ids, q, scores[p], "greedy", eos, cap, self.rng)
            self.assertEqual((out.emitted, out.accepted, out.reached, out.terminal),
                             (expected, accepted, reached, terminal))

    def test_sampling_marginal(self):
        q = torch.tensor([.62, .27, .11])
        p = torch.tensor([.15, .47, .38])
        scores = torch.stack((p.log(), p.log()))
        counts = torch.zeros(3)
        for _ in range(5000):
            ids = torch.multinomial(q, 1, generator=self.rng)
            out = verify(ids, q.log()[None], scores, "stochastic", set(), 1, self.rng)
            counts[out.emitted[0]] += 1
        self.assertLess(float((counts / counts.sum() - p).abs().max()), .025)

    def test_clean_boundary_and_branch_crop(self):
        self.teacher.begin([3, 6, 2, 4])
        self.assertEqual(self.teacher.native(2, 2)[0].shape[-2], 2)
        actual = self.teacher.verify(4, torch.tensor([3, 8, 2]))
        with self.assertRaises(RuntimeError):
            self.teacher.native(2, None)
        failed = self.teacher.commit(1, True)
        self.assertEqual(failed.shape, (3, 2, 16))
        clean_k = self.teacher.native(2, None)[0].clone()
        self.assertEqual(clean_k.shape[-2], 5)
        # Recompute every reference conditional independently on precisely its antecedent.
        for j in range(4):
            prefix = [3, 6, 2, 4] + [3, 8, 2][:j]
            full = self.target.model(torch.tensor([prefix]), past_key_values=None)
            logits = self.target.head(full.last_hidden_state[0, -1])
            torch.testing.assert_close(logits, actual[j], atol=1e-6, rtol=1e-6)
        full = self.target.model(torch.tensor([[3, 6, 2, 4, 3]]), past_key_values=None)
        torch.testing.assert_close(clean_k, full.past_key_values.layers[2].keys)

    def test_cycle_gradients_and_phases(self):
        for mode in ["recurrent", "matched_fresh", "stop_reserve_grad", "always_refresh"]:
            cfg = replace(self.c, mode=mode)
            model = ReserveB(cfg)
            banks = []
            def record(_, args, output):
                output[0].retain_grad()
                banks.append(output[0])
            hook = model.register_forward_hook(record)
            result = train_cycle(model, self.teacher, [2, 8], generator=self.rng)
            hook.remove()
            result.loss.backward()
            self.assertEqual(result.queries, [7] * 4 if mode == "always_refresh" else [16, 16, 16, 7])
            self.assertEqual(result.loss_rows, sum(result.reached))
            self.assertTrue(torch.isfinite(result.loss))
            self.assertIsNotNone(model.head.table.weight.grad)
            self.assertTrue(all(p.grad is None for p in self.target.parameters()))
            if mode != "always_refresh":
                self.assertEqual(bool(banks[0].grad[7:].abs().sum()), mode == "recurrent")
            self.assertIsNone(self.teacher.cache)

    def test_selection_and_context_boundary(self):
        from training.train_reserve import output_cap, validate
        self.assertEqual(output_cap([1] * 8191, 32), 1)
        with self.assertRaises(ValueError):
            output_cap([1] * 8192, 32)
        row = {"prompt_ids": [2, 1], "id": "fixture", "completion_ids": [3, 5]}
        settings = SimpleNamespace(seed=3, validation_prompts=1, decode="alternating",
                                   temperature=1., max_new_tokens=32)
        self.target.to(torch.bfloat16)
        def selection(interrupted=False):
            return validate(self.model, self.teacher, [row], settings, [], torch.device("cpu"), [interrupted])
        self.assertEqual(selection(), selection())
        self.assertIsNone(selection(True))
        self.assertTrue(self.model.training)

    def test_warmup_and_actual_branch_masks(self):
        past = []
        def record(antecedent, logits):
            past.append(antecedent)
            return logits
        result = train_cycle(self.model, self.teacher, [2], generator=self.rng, phase="warmup",
                             max_new_tokens=3, target_logits_fn=record)
        ids = self.target.model.calls[-1]
        self.assertEqual(ids[0], 2)
        self.assertEqual(past, [ids[:n] for n in range(1, len(ids) + 1)])
        self.assertEqual(result.loss_rows, 3)
        self.assertEqual(result.widths, [3])

    def test_bf16_cycle_and_partial_readout(self):
        self.target.to(torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = train_cycle(self.model, self.teacher, [3, 4], generator=self.rng, mode="stochastic")
        result.loss.backward()
        self.assertTrue(torch.isfinite(result.loss))
        self.assertEqual(result.queries, [16, 16, 16, 7])
        self.assertEqual(self.model.offsets.dtype, torch.float32)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()
                            if p.grad is not None))

    def test_deterministic_anchors_and_optimizer_restore(self):
        from training.train_reserve import TrainingRows, atomic_checkpoint
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            rev = "a" * 40
            rows = [{"id": str(i), "conversation_id": str(i), "group_id": str(i), "source": "fixture",
                     "split": "train", "target_revision": rev, "tokenizer_revision": rev,
                     "prompt_ids": [4, i], "completion_ids": [1, 2, 3],
                     "assistant_loss_mask": [0, 0, 1, 1, 1]} for i in range(5)]
            corpus = folder / "train.jsonl"
            corpus.write_text("".join(json.dumps(r) + "\n" for r in rows))
            original = TrainingRows(corpus, rev, 42)
            replay = TrainingRows(corpus, rev, 42)
            seq = [original.anchor(i) for i in range(13)]
            self.assertEqual(seq[7:], [replay.anchor(i) for i in range(7, 13)])
            self.assertEqual(len(set(row_id for _, row_id, _ in seq[:5])), 5)
            self.assertTrue(all(tokens == [4, int(row_id)] + [1, 2, 3][:pre]
                                for tokens, row_id, pre in seq))
            original.close()
            replay.close()
            opt = torch.optim.AdamW(self.model.parameters(), lr=.001)
            def update(model, optimizer, cursor):
                optimizer.zero_grad()
                rng = torch.Generator().manual_seed(42 + cursor)
                cycle = train_cycle(model, self.teacher, seq[cursor][0], generator=rng, mode="stochastic")
                cycle.loss.backward()
                optimizer.step()
            update(self.model, opt, 0)
            ckpt = folder / "checkpoint.pt"
            atomic_checkpoint(ckpt, {"model": self.model.state_dict(), "optimizer": opt.state_dict()})
            restored = ReserveB(self.c)
            resumed_opt = torch.optim.AdamW(restored.parameters(), lr=.001)
            record = torch.load(ckpt, weights_only=True)
            restored.load_state_dict(record["model"])
            resumed_opt.load_state_dict(record["optimizer"])
            update(restored, resumed_opt, 1)
            update(self.model, opt, 1)
            for a, b in zip(restored.parameters(), self.model.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_pruned_last_round(self):
        self.teacher.begin([5, 3])
        x, pos = self.model(self.teacher, 3, 1, 0)
        from training.reserve_b import History
        h = History(x, pos, torch.tensor([2, 1]), 0, None)
        self.teacher.verify(3, torch.tensor([2, 1]))
        self.teacher.commit(0, True)
        all_rows, _ = self.model(self.teacher, 2, 2, 2, h)
        pruned, _ = self.model(self.teacher, 2, 2, 3, h)
        torch.testing.assert_close(all_rows[:7], pruned)


if __name__ == "__main__":
    unittest.main()
