"""Check cache views, owner order and the attention dispatch on CPU."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from test_paired_qwen import TinyQwen, draft
from training.reuse import paired_qwen, private_qwen


def cpu_engine():
    model = TinyQwen().eval()
    engine = paired_qwen.PairedQwen(model, 128, fixed=False, owners=4, row_limit=128)
    engine.fixed = True  # Generate fixed-layout routes with CPU projections.
    return engine


def build(engine):
    with patch.object(private_qwen, "PairedQwen", return_value=engine) as make:
        result = private_qwen.pair(engine.target, engine.capacity)
        make.assert_called_once_with(engine.target, 128, fixed=True, owners=4, row_limit=128)
        return result


class PrivateQwen(TestCase):
    def test_shared_storage_and_separate_graphs(self):
        engine = cpu_engine()
        for i, bank in enumerate(engine.banks):
            bank.storage.fill_(i)
        baseline, grouped = build(engine)
        self.assertIs(baseline.banks, grouped.banks)
        self.assertIsNot(baseline.graphs, grouped.graphs)
        self.assertIsNone(baseline.grouped_attention)
        for i, bank in enumerate(grouped.banks):
            self.assertTrue(bank.uniform_norm and bank.uniform_silu)
            self.assertTrue((bank.storage == i).all())
            for layer, planes in bank.bank.items():
                for j, plane in enumerate(planes):
                    self.assertEqual(plane.data_ptr(), bank.storage[layer, j].data_ptr())

    def test_existing_graphs_prohibit_relocation(self):
        engine = cpu_engine()
        original = engine.banks[0].storage
        for obj, name in [(engine, "graphs"), (engine.banks[3], "graphs"),
                          (engine.banks[2], "tree_graph"), (engine.banks[1], "routed_graphs")]:
            with patch.object(obj, name, object()), self.assertRaisesRegex(ValueError, "before graph"):
                build(engine)
            self.assertIs(engine.banks[0].storage, original)

    @torch.inference_mode()
    def test_reordered_subsets_and_singleton(self):
        torch.manual_seed(57)
        base, grouped = build(cpu_engine())
        blocks = []
        for i, start in enumerate((1, 37, 63, 96)):
            ids, tree = draft(32)
            blocks.append(base.block(i, ids, start, tree))

        def separate(bank, i, attn, block, positions, cos, sin, route, q, k, v):
            return q + torch.cat((k, v), -1)

        def attend(q, k, v, attn, cos, sin, slots, key, value, positions, route, owners):
            self.assertEqual(owners, active)
            self.assertEqual(q.size(1), 32*len(active))
            self.assertEqual(k.size(1), q.size(1))
            self.assertEqual(v.size(1), q.size(1))
            layer = len(calls)
            for i, bank in enumerate(base.banks):
                self.assertEqual(key[i].data_ptr(), bank.bank[layer][0].data_ptr())
                self.assertEqual(value[i].data_ptr(), bank.bank[layer][1].data_ptr())
            for i, b in enumerate(batch):
                rows = slice(i*32, (i+1)*32)
                self.assertTrue(torch.equal(slots[rows], b.slots))
                actual = positions[rows], cos[:, :, rows], sin[:, :, rows], route[rows]
                expected = paired_qwen.layout(base.banks[b.owner], b, True)
                for x, y in zip(actual, expected, strict=True):
                    self.assertTrue(torch.equal(x, y))
            calls.append((cos, sin, slots, positions, route))
            return q + torch.cat((k, v), -1)

        modules = {"training.reuse.private_kernels": NS(attend=attend),
                   "training.reuse.pointwise": NS(rms=lambda x, norm: norm(x),
                                                  activated=lambda gate, up: torch.nn.functional.silu(gate)*up)}
        with patch.dict("sys.modules", modules), patch.object(paired_qwen, "bank_attention", separate):
            for active in ((3, 1), (2, 0, 3), (2, 1, 3, 0), (1,)):
                calls = []
                batch = [blocks[i] for i in active]
                expected = base.step(batch)
                actual = grouped.step(batch)
                for a, b in zip(actual, expected, strict=True):
                    self.assertTrue(torch.equal(a.logits, b.logits))
                self.assertEqual(len(calls), 2 if len(active) > 1 else 0)
                if calls:
                    for a, b in zip(*calls, strict=True):
                        self.assertIs(a, b)
            chain = base.block(0, blocks[0].tokens, 1)
            with self.assertRaisesRegex(ValueError, "32-row tree"):
                grouped.step([chain, blocks[1]])
