import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from training.qualify_refresh_warmup import check_receipt, check_update, digest, material, workload


class RefreshQualificationTests(unittest.TestCase):
    rev = "a" * 40

    def row(self, size):
        return {"id": f"turn-{size}", "conversation_id": f"c-{size}", "source": "fixture", "group_id": "f",
                "split": "train", "target_revision": self.rev, "tokenizer_revision": self.rev,
                "prompt_ids": [1, 2], "completion_ids": [3] * size, "assistant_loss_mask": [0, 0] + [1] * size}

    def test_all_real_caps_use_one_identical_nontruncated_answer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = root / "turns.jsonl"
            rows.write_text("".join(json.dumps(self.row(size)) + "\n" for size in (3, 140)))
            (root / "manifest.json").write_text(json.dumps({"identity": {"revision": self.rev, "split":"train"},
                                                            "files": {"turns.jsonl": digest(rows)}}))
            real, _ = material(root, self.rev, "real")
            self.assertEqual(real["id"], "turn-140")
            self.assertIs(workload(real, "real"), real)
            source, _ = material(root, self.rev, "window")
            self.assertEqual(source["id"], "turn-3")
            artificial = workload(source, "window")
            self.assertEqual((len(artificial["prompt_ids"]), len(artificial["completion_ids"])), (4096, 4096))
            rows.write_text("changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                material(root, self.rev, "real")

    def test_receipts_need_context_distinct_anchors_finite_gradient_and_adam(self):
        event = {"work":{"teacher_token_rows":8192, "teacher_backbone_calls":1, "anchors":8,
                         "supervised_prediction_rows":56}, "observed_teacher_input_lengths":[8192],
                 "anchor_cuts":list(range(8)), "anchor_widths":[7] * 8, "adam_step":2,
                 "changed_weight_values":10, "kl":4.1, "seconds":2., "supervised_rows_per_second":28., "grad_norm":1., "peak_allocated_bytes":50,
                 "peak_reserved_bytes":60, "device_bytes":80}
        check_update(event, 8, 8192, 2)
        for key, value in (("observed_teacher_input_lengths",[4096,4096]), ("anchor_cuts",[0]*8),
                           ("anchor_widths",[7]*7+[6]), ("adam_step",1), ("changed_weight_values",0),
                           ("grad_norm",float("nan")), ("peak_reserved_bytes",40)):
            invalid = deepcopy(event)
            invalid[key] = value
            with self.assertRaises(RuntimeError):
                check_update(invalid, 8, 8192, 2)

        identity = {"case": "window", "anchors": 8}
        receipt = {"status": "passed", "identity": identity, "job_id": "10", "gpu":"NVIDIA H100", "visible_devices":1,
                   "uuid": "00000000-0000-0000-0000-000000000001",
                   "updates": [dict(event, iteration=i, adam_step=i) for i in (1, 2)]}
        check_receipt(receipt, identity, 8192)
        for key, value in (("updates", []), ("uuid", "unknown"), ("visible_devices", 2), ("status", "failed")):
            bad = deepcopy(receipt)
            bad[key] = value
            with self.assertRaises(ValueError):
                check_receipt(bad, identity, 8192)
