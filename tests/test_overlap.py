from copy import deepcopy
import unittest

import torch
from torch.nn import functional as F

from test_compact import Frozen, TOY, ROW
from training.reuse.compact import Compact
from training.reuse.overlap import (OverlapDraft, backward_turn, components,
                                    prepare_turn, sample_positions, slot_weights)
from training.refresh_warmup import sample_cuts


class TestOverlap(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.model = OverlapDraft(TOY)
        self.target = Frozen()

    def test_initialized_after_shared_parameters(self):
        torch.manual_seed(42)
        base = Compact(TOY)
        for k, p in base.named_parameters():
            self.assertTrue(torch.equal(p, self.model.get_parameter(k)))
        prev = torch.randn(3, 7, TOY.target)
        torch.testing.assert_close(self.model.correction(prev), base.correction(prev))

    def test_matched_and_assistant_positions(self):
        for n in (2, 5, 66, 233, 1000):
            small = sample_positions(n, 64, 42, 4, "matched")
            self.assertEqual(small, sample_cuts(n, 64, 42, 4))
            self.assertEqual(small, sample_positions(n, 512, 42, 4, "matched")[:64])
            inside = sample_positions(n, 512, 42, 4, "assistant")
            self.assertEqual(len(set(inside)), min(512, n-1))
            self.assertTrue(1 <= min(inside) <= max(inside) < n)
        with self.assertRaises(ValueError):
            sample_positions(1, 64, 42, 4, "assistant")

    def test_recorded_targets_and_real_predecessors(self):
        pred, z, h, ids, mask = prepare_turn(self.model, self.target, ROW, [0, 3])
        self.assertEqual(ids[0, :4].tolist(), ROW["completion_ids"])
        self.assertEqual(mask.sum(1).tolist(), [4, 1])
        self.assertFalse(h.requires_grad)
        torch.testing.assert_close(z[0, :4], self.model.previous(
            self.target.emb(torch.tensor([3, 2, 5, 6]))))
        changed = dict(ROW, completion_ids=[8, 6, 2, 1])
        alt = prepare_turn(self.model, self.target, changed, [0, 3])
        torch.testing.assert_close(pred[0], alt[0][0])
        torch.testing.assert_close(z[0, 0], alt[1][0, 0])

    def test_confidence_target_is_detached_and_masked(self):
        scores = torch.tensor([[[1., 2.], [3., -8.]]], requires_grad=True)
        gold = -scores.detach()
        conf = torch.tensor([[.25, .75]], requires_grad=True)
        mask = torch.tensor([[True, False]])
        sums, _ = components(scores, gold, torch.tensor([[0, 1]]), conf, slot_weights(mask))
        sums[2].backward()
        self.assertEqual(float(scores.grad.abs().max()), 0.)
        overlap = torch.minimum(scores.softmax(-1), gold.softmax(-1)).sum(-1)
        torch.testing.assert_close(conf.grad, (conf.sigmoid() - overlap)*mask)

    def test_separate_confidence_changes_only_the_shared_gradient(self):
        cuts = [0, 1, 3]
        joint, detached = deepcopy(self.model), deepcopy(self.model)
        a = backward_turn(joint, self.target, ROW, cuts, 1, 2)
        b = backward_turn(detached, self.target, ROW, cuts, 1, 2, separate=True)
        torch.testing.assert_close(a, b)
        x, z, h, y, valid = prepare_turn(self.model, self.target, ROW, cuts)
        gold = self.target.head(h)
        draft = self.target.head(x) + self.model.bias_out(z)
        w = slot_weights(valid)
        sums, _ = components(draft, gold, y, self.model.confidence_logits(x, z), w)
        ((.1 * sums[0] + .9 * sums[1]) / (w.sum() + 1e-6)).backward()
        for key, p in detached.named_parameters():
            other = joint.get_parameter(key)
            if key.startswith("confidence."):
                torch.testing.assert_close(p.grad, other.grad)
                self.assertGreater(p.grad.abs().sum(), 0)
            else:
                torch.testing.assert_close(p.grad, self.model.get_parameter(key).grad,
                                           atol=1e-7, rtol=1e-5)
        self.assertFalse(torch.equal(joint.bias_in.weight.grad, detached.bias_in.weight.grad))

    def test_chunked_all_gradients(self):
        row = dict(ROW, completion_ids=ROW["completion_ids"]*3)
        for cuts in ([0, 1, 5, 8, 11], [11], [2, 3, 4]):
            ref = deepcopy(self.model)
            x, z, h, y, valid = prepare_turn(ref, self.target, row, cuts)
            gold = self.target.head(h)
            draft = self.target.head(x) + ref.bias_out(z)
            pred = ref.confidence_logits(x, z)
            w = slot_weights(valid)
            p, q = gold.softmax(-1), draft.softmax(-1)
            overlap = torch.minimum(p, q).sum(-1).detach()
            ce = -draft.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(pred, overlap, reduction="none")
            loss = (w*(.1*ce + .9*(q-p).abs().sum(-1) + bce)).sum()/(w.sum()+1e-6)
            (loss / 8).backward()
            for size in (1, 3, 64):
                run = deepcopy(self.model)
                result = backward_turn(run, self.target, row, cuts, 8, size)
                torch.testing.assert_close(result[0], loss)
                self.assertEqual(int(result[-2]), int(valid.sum()))
                for key, p in ref.named_parameters():
                    self.assertIsNotNone(p.grad)
                    torch.testing.assert_close(p.grad, run.get_parameter(key).grad, atol=1e-7, rtol=1e-5)
            self.assertTrue(all(p.grad is None for p in self.target.parameters()))

    def test_bfloat16_cross_entropy_follows_the_selected_recipe(self):
        torch.manual_seed(489)
        logits = torch.randn(2,7,17).bfloat16()
        targets = torch.randn_like(logits)
        ids = torch.arange(14).reshape(2,7)
        weights = torch.ones_like(ids).float()
        confidence = torch.randn_like(weights)
        recorded = []
        for native, scores in ((False, logits.float()), (True, logits)):
            terms, _ = components(logits,targets,ids,confidence,weights,native_precision=native)
            expected = F.cross_entropy(scores.flatten(0,1),ids.flatten(),reduction="none").float().sum()
            torch.testing.assert_close(terms[0],expected,atol=0,rtol=0)
            recorded.append(terms[0].item())
        self.assertNotEqual(*recorded)

    def test_direct_bf16_transfer_uses_the_unpromoted_token_scores(self):
        student,target = self.model.bfloat16(), self.target.bfloat16()
        row = dict(ROW, completion_ids=ROW["completion_ids"]*3)
        cuts = [1,2,8]
        x,z,h,y,valid = prepare_turn(student,target,row,cuts)
        logits = target.head(x) + student.bias_out(z)
        w = slot_weights(valid)
        losses = F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
        expected = (w*losses.float()).sum()/(w.sum()+1e-6)
        actual = backward_turn(student,target,row,cuts,512)
        torch.testing.assert_close(actual[1],expected,atol=0,rtol=0)

    def test_invalid_chunk(self):
        with self.assertRaises(ValueError):
            backward_turn(self.model, self.target, ROW, [1], 8, 0)


if __name__ == "__main__":
    unittest.main()
