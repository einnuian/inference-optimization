"""Check slot conditioning against the dense training computation and masked branches."""
import unittest
import torch

from training.reuse.compact import Compact, CompactDraft
from training.reuse.compact_graph import CapturedCompact
from training.reuse.decode import decode_head
from training.reuse.diagnostic import compact_score
from training.reuse.gated import Gated, RULES
from training.reuse.mtp_tree import propose
from training.reuse.supervision import distill

try:
    from test_compact import TOY, Frozen, ROW
except ImportError:
    from .test_compact import TOY, Frozen, ROW


class TestGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(451)
        self.net = Frozen()

    def test_zero_gate_is_original_and_gradients_are_finite(self):
        torch.manual_seed(42)
        control = Compact(TOY)
        loss, stats = distill(control, self.net, ROW, [0, 1, 2, 3], "prefix")
        for rule in RULES:
            torch.manual_seed(42)
            model = Gated(rule, TOY)
            actual, summary = distill(model, self.net, ROW, [0, 1, 2, 3], "prefix")
            self.assertTrue(torch.equal(summary, stats))
            self.assertTrue(torch.equal(actual, loss))
            self.assertEqual(sum(p.numel() for p in model.parameters()) -
                             sum(p.numel() for p in control.parameters()), TOY.target*TOY.rank)
            actual.backward()
            self.assertTrue(torch.isfinite(model.modulate.weight.grad).all())
            self.assertGreater(model.modulate.weight.grad.abs().sum(), 0.)
            self.assertTrue(all(p.grad is None for p in self.net.parameters()))

    def test_only_context_gate_responds_to_different_slots(self):
        h = torch.randn(2, TOY.slots, TOY.target)
        prev = torch.zeros(2, TOY.slots, dtype=torch.long)
        for rule in RULES:
            model = Gated(rule, TOY)
            with torch.no_grad():
                model.modulate.weight.normal_()
            logits = model.correction_for(self.net.emb(prev), h)
            self.assertEqual(torch.equal(logits[:, 0], logits[:, 2]), rule == "token")
            head = model.transition(self.net.emb, h)
            torch.testing.assert_close(head.compute_step_bias(prev.flatten(), None).reshape_as(logits), logits)
            for i in range(7):
                torch.testing.assert_close(head.bias_at_slot(prev[:, i], i), logits[:, i])
            with self.assertRaises(ValueError):
                head.bias_at_slot(prev[:, 0], 7)

    def test_tree_conditions_on_the_right_predecessor_and_position(self):
        for rule in RULES:
            model = Gated(rule, TOY)
            with torch.no_grad():
                model.modulate.weight.normal_()
            h = torch.randn(2, 7, TOY.target)
            anchor = torch.tensor([2, 4])
            wrapper = CompactDraft(model, self.net, "fresh")
            base = wrapper.logits(h)
            head = wrapper.markov_head
            chain = decode_head(wrapper, base, anchor)
            for mode in ("parallel", "recursive"):
                grid = propose(head, base, anchor, mode, 8)
                if mode == "recursive":
                    self.assertTrue(torch.equal(chain, grid.chain()))
                pred = torch.cat([anchor[:, None, None].expand(-1, 1, 8), grid.candidates[:, :-1]], 1)
                for j in range(8):
                    all_scores = base + model.correction_for(self.net.emb(pred[:, :, j]), h)
                    expected = all_scores.gather(2, grid.candidates)
                    torch.testing.assert_close(grid.scores[:, :, j], expected)

    def test_history_and_single_token_replay(self):
        for rule in RULES:
            net = self.net.bfloat16()
            m = Gated(rule, TOY)
            opt = torch.optim.AdamW(m.parameters(), lr=.01)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, _ = distill(m, net, ROW, [0, 1, 2, 3], "prefix")
            loss.backward()
            opt.step()
            m.eval().bfloat16()
            ids = torch.tensor([[1, 2, 5, 9, 4, 6, 7]])
            eager, graph = CompactDraft(m, net, "fresh"), CapturedCompact(m, net, "graph-7")
            for start in (6, 2, 4):
                state = net.model(ids[:, :start])
                for draft in (eager, graph):
                    draft.begin(ids, state, None, start)
                a = eager.propose(ids, start)[0]
                b = graph.propose(ids, start)[0]
                self.assertTrue(torch.equal(a.ids, b.ids))
                gold = a.ids[0, :4].tolist()
                frame = dict(memory=eager.raw, previous=ids[0, start:start+1], greedy=gold)
                teacher = net.head(torch.randn(1, TOY.target).bfloat16())
                stats = compact_score(m, net, frame, teacher, trace_ranks=True)
                self.assertEqual(stats["greedy_ranks"], [1]*4)
                self.assertEqual(stats["hits"], 4)
            with self.assertRaises(ValueError):
                CompactDraft(m, net, "repair")
            with self.assertRaises(ValueError):
                m.correction(torch.randn(1, TOY.target))

    def test_predictions_ignore_future_training_features(self):
        for rule in RULES:
            m = Gated(rule, TOY)
            with torch.no_grad():
                m.modulate.weight.normal_()
            features = [torch.randn(12, TOY.target, requires_grad=True) for _ in TOY.taps]
            x = torch.randn(1, TOY.target)
            h = m(m.memory(features), torch.tensor([6]), x)
            g = m.correction_for(x[:, None].expand_as(h), h)
            gradients = torch.autograd.grad((self.net.head(h)+g).sum(), features)
            for value in gradients:
                self.assertTrue(torch.isfinite(value).all())
                self.assertEqual(value[:2].abs().sum(), 0.)
                self.assertEqual(value[6:].abs().sum(), 0.)
