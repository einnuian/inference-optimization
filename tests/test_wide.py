import unittest
from types import SimpleNamespace

import torch

from training.reuse.decode import decode_head
from training.reuse.extension import shortlist
from training.reuse.wide import indexed, prefix_maps, WideDraft


class TestWide(unittest.TestCase):
    def test_prefix_maps(self):
        g = torch.Generator().manual_seed(81)
        for n in [1, 2, 3, 6, 7, 8, 11, 15]:
            a = torch.randint(9, (8, n, 9), generator=g)
            index = torch.zeros(8, 1, dtype=torch.long)
            out = []
            for t in range(n):
                index = a[:, t].gather(-1, index)
                out.append(index)
            self.assertTrue(torch.equal(prefix_maps(a), torch.stack(out, dim=1)))

    @torch.inference_mode()
    def test_indexed_path(self):
        g = torch.Generator().manual_seed(52)
        for n in [1, 7, 15]:
            u, v = [torch.randn(30, 8, generator=g) for _ in range(2)]
            model = SimpleNamespace(markov_head=SimpleNamespace(
                markov_head_type="vanilla", markov_w1=lambda t: u[t],
                markov_w2=SimpleNamespace(weight=v), compute_step_bias=lambda t, h: u[t] @ v.T))
            base = torch.randn(4, n, 30, generator=g)
            ids = torch.randint(30, (4,), generator=g)
            for _ in range(2):
                full = decode_head(model, base, ids)
                self.assertTrue(torch.equal(indexed(model, base, ids, 30), full))
                self.assertTrue(torch.equal(indexed(model, base, ids, 8), shortlist(model, base, ids, 8)))
                u.zero_()
                base.zero_()

    def test_parallel_dflash_control(self):
        from training.reuse.pilot import make
        model = SimpleNamespace(markov_head=None)
        for policy in ("open-15-full", "stair-15-full"):
            draft = make(model, "dflash-deepspec", policy)
            self.assertEqual(draft.width, 15)
            self.assertFalse(draft.allow_empty)
        with self.assertRaises(ValueError):
            make(model, "dflash-deepspec", "open-7-schedule")

    def test_reject_invalid_mode(self):
        self.assertRaises(ValueError, WideDraft, None, "read-16-index")
        self.assertRaises(ValueError, WideDraft, None, "invalid-15-index")

    @torch.inference_mode()
    def test_live_shapes(self):
        from training.reuse.wide import WIDE
        from training.reuse.extension import visibility
        g = torch.Generator().manual_seed(12)
        scores = torch.randn(1, 15, 70, generator=g)
        w = torch.randn(70, 8, generator=g)
        head = SimpleNamespace(markov_head_type="vanilla", markov_w1=lambda t: w[t],
                               markov_w2=SimpleNamespace(weight=w),
                               compute_step_bias=lambda t, h: w[t]@w.T)
        model = SimpleNamespace(markov_head=head, mask_token_id=0,
                                embed_tokens=lambda x: x, compute_logits=lambda h: h)
        tokens = torch.ones(1, 24, dtype=torch.long)
        for name in WIDE[1:]:
            x = WideDraft(model, name)
            crop = []
            x.cache = SimpleNamespace(get_seq_length=lambda: 2, crop=crop.append)
            x.slices = [torch.randn(1, 3, 4, generator=g)]
            x.positions = torch.arange(32)[None]
            x.mask = None
            n = 7 if x.mode == "last" else x.width
            if x.mode not in {"open", "last"}:
                x.mask = torch.ones((1, 1, n, 32), dtype=torch.bool)
                x.mask[..., -n:] = visibility(n, x.mode, "cpu")
            def backbone(**kwargs):
                self.assertEqual(kwargs["position_ids"].tolist(), [list(range(2, 5+n))])
                mask = kwargs["attention_mask"]
                if mask is not None:
                    self.assertEqual(mask.size(-1), 5+n)
                    self.assertTrue(mask[..., :5].all())
                    self.assertFalse(mask[..., :7, 12:].any())
                return scores[:, :n]
            model._forward_backbone = backbone
            b, reused = x.propose(tokens, 5)
            self.assertFalse(reused)
            self.assertEqual(crop, [5])
            self.assertEqual(b.ids.shape, (1, x.width))
            if x.mode == "last":
                full = torch.cat([scores[:, :7], scores[:, 6:7].expand(-1, 8, -1)], dim=1)
                self.assertTrue(torch.equal(b.ids, decode_head(model, full, tokens[:, 5])))
