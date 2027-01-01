"""Check the fixed draft vocabulary using synthetic completion counts on CPU."""
from collections import Counter
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from training.native_export_contract import TARGET
from training.reuse import narrow, train, vocabulary
from training.reuse.artifacts import digest
from training.reuse.readout_order import WIDTH, load_order, verify_order


class ReadoutOrder(TestCase):
    def test_only_training_completions_contribute(self):
        folder = Path("study/data/local-round1")
        tr, val = MagicMock(), MagicMock()
        for rows, split, size in ((tr, "train", 18618), (val, "validation-selection", 2098)):
            rows.path = folder / (split + ".jsonl")
            rows.groups = {split}
            rows.sha256 = split
            rows.__len__.return_value = size
        files = {rows.path.name: rows.sha256 for rows in (tr, val)}
        # Counter accepts a mapping, so the fixture keeps all counts in one small row.
        counts = Counter(range(67214))
        counts[11] += 14498356 - len(counts)
        first = vocabulary.selection(tr, 1)[0]
        tr.__getitem__.side_effect = lambda i: dict(completion_ids=counts if i == first else [],
                                                   prompt_ids=[90000])
        expected = [11] + [i for i in range(67214) if i != 11]
        with patch.object(vocabulary, "RegeneratedRows", side_effect=[tr, val]) as reader, \
                patch.object(train, "read", return_value=dict(files=files)), \
                patch.object(train, "sha_file", return_value=train.DATA_SHA), \
                patch.object(narrow, "ORDER_SHA", digest(expected)):
            order, receipt = load_order("study")
            self.assertEqual(order.device.type, "cpu")
            self.assertEqual(order.dtype, torch.long)
            self.assertEqual(order.tolist(), expected)
            self.assertEqual(receipt["order_sha256"], digest(expected))
            self.assertEqual(receipt["width"], 32768)
            self.assertEqual(receipt["turns"], 18432)
            self.assertEqual(tr.__getitem__.call_count, 18432)
            self.assertEqual(reader.call_count, 2)
            reader.assert_any_call(tr.path, split="train", revision=TARGET)
            reader.assert_any_call(val.path, split="validation_selection", revision=TARGET)
            val.__getitem__.assert_not_called()
        tr.close.assert_called_once_with()
        val.close.assert_called_once_with()
        with patch.object(narrow, "ORDER_SHA", digest(expected)):
            verify_order(json.loads(json.dumps(receipt)))
            for key, value in dict(split="validation_selection", field="prompt_ids",
                                   order_sha256="0"*64, manifest_sha256="0"*64, width=float(WIDTH),
                                   turns=1, extra=True).items():
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verify_order({**receipt, key: value})
            del receipt["ranking"]
            with self.assertRaises(ValueError):
                verify_order(receipt)

    def test_changed_order_stops_setup(self):
        with patch.object(narrow, "frequency_order", return_value=torch.arange(67214)):
            with self.assertRaisesRegex(ValueError, "Training-only vocabulary changed"):
                load_order("study")
