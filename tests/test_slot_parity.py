"""Verify shape coverage and numerical safeguards in the four-slot decoder."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch

from test_static_qwen import TinyQwen
from training.reuse.paired_qwen import PairedQwen, TreeQwen
from training.reuse import slot_parity as s


class SlotNumerics(TestCase):
    def test_unequal_lengths_and_cache_ownership(self):
        torch.manual_seed(123)
        model = TinyQwen().eval()
        e = PairedQwen(model, 128, fixed=False, owners=4)
        prompts = [torch.randint(40, (1, 8)) for _ in range(4)]
        def prefill(bank, ids, positions, *args, **kwargs):
            # The tiny fixture implements the projection layers directly.
            return bank.step(ids, positions[0])
        with patch.object(s, "CPU_LENGTHS", (7, 13, 8, 17)), \
                patch.object(TreeQwen, "__call__", prefill):
            records = s.probe(e, prompts)
            self.assertEqual(sum(r["width"] for r in records), 260)
            self.assertTrue(all(r["identical_decisions"] == r["width"] for r in records))
            with self.assertRaises(ValueError):
                s.validate(records[:-1], fixed=False)

    def test_strict_gpu_check_even_when_greedy_output_matches(self):
        records = [dict(mode=k, owner=i, prefix=s.LENGTHS[i], width=w, identical_cache=True,
                        identical_decisions=w, identical_logits=True, first_changed_state=None, finite=True)
                   for k, sizes in s.GEOMETRY for i, w in enumerate(sizes) if w]
        s.validate(records, fixed=True)
        for key, value in (("finite", False), ("identical_logits", False), ("identical_decisions", 0),
                           ("first_changed_state", 1), ("identical_cache", False), ("owner", 2)):
            changed = deepcopy(records)
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.validate(changed, fixed=True)
