"""Exercise GPU selection through the training entry point before model loading."""
from contextlib import contextmanager
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training.train_reserve import require_training_device, train


class SnapshotReached(Exception):
    pass


@contextmanager
def allocated_gpu(actual, expected=None, count=1, cuda=True, bf16=True):
    with patch.dict(os.environ):
        os.environ.pop("HPML_EXPECTED_GPU", None)
        if expected is not None:
            os.environ["HPML_EXPECTED_GPU"] = expected
        with patch("torch.cuda.is_available", return_value=cuda), \
             patch("torch.cuda.is_bf16_supported", return_value=bf16), \
             patch("torch.cuda.device_count", return_value=count), \
             patch("torch.cuda.get_device_name", return_value=actual):
            yield


class TrainingGpuSelectionTests(unittest.TestCase):
    def test_real_train_entry_reaches_snapshot_on_each_selected_gpu(self):
        for gpu in ("NVIDIA RTX A6000", "NVIDIA L40", "NVIDIA L40S"):
            with self.subTest(gpu=gpu), allocated_gpu(gpu, gpu):
                snapshot = Mock()
                snapshot.read_text.side_effect = SnapshotReached
                with self.assertRaises(SnapshotReached):
                    train(SimpleNamespace(teacher_snapshot=snapshot), [False])

    def test_default_h100_selection(self):
        with allocated_gpu("NVIDIA H100 80GB HBM3"):
            self.assertEqual(str(require_training_device()), "cuda:0")

    def test_alternate_gpu_requires_explicit_selection(self):
        with allocated_gpu("NVIDIA L40"):
            with self.assertRaisesRegex(RuntimeError, "requires H100"):
                require_training_device()

    def test_l40_and_l40s_are_distinct(self):
        for actual, expected in (("NVIDIA L40", "NVIDIA L40S"), ("NVIDIA L40S", "NVIDIA L40")):
            with self.subTest(actual=actual), allocated_gpu(actual, expected):
                with self.assertRaisesRegex(RuntimeError, "allocated device"):
                    require_training_device()

    def test_unknown_selection_fails(self):
        with allocated_gpu("NVIDIA L40", "anything"):
            with self.assertRaisesRegex(RuntimeError, "Unsupported"):
                require_training_device()

    def test_exactly_one_device_is_required(self):
        for count in (0, 2):
            with self.subTest(count=count), allocated_gpu("NVIDIA L40", "NVIDIA L40", count=count):
                with self.assertRaisesRegex(RuntimeError, "exactly one"):
                    require_training_device()

    def test_cuda_and_bf16_are_required(self):
        for cuda, bf16 in ((False, True), (True, False)):
            with self.subTest(cuda=cuda, bf16=bf16), allocated_gpu(
                    "NVIDIA L40", "NVIDIA L40", cuda=cuda, bf16=bf16):
                with self.assertRaisesRegex(RuntimeError, "BF16"):
                    require_training_device()


if __name__ == "__main__":
    unittest.main()
