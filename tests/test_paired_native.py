"""Require a single native call and a separate record of each completion."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training.reuse.paired_native import call
from training.reuse.native_engine import sgl_options


def row(n, ids, **metadata):
    return dict(output_ids=ids, meta_info=dict(prompt_tokens=n, completion_tokens=len(ids), **metadata))


@patch("torch.cuda.synchronize")
class NativePairs(unittest.TestCase):
    def setUp(self):
        self.ids = [[1, 2], [4, 5, 6]]
        self.native = SimpleNamespace(name="target", engine=Mock())

    def test_queue_changes_the_active_limit_and_submits_all_inputs(self, _):
        for engine in ("target", "dspine"):
            files = dict(target="q", dspine="d")
            default = sgl_options(engine, files)
            options = sgl_options(engine, files, two_slots=True)
            self.assertEqual(options, dict(default, max_running_requests=2, cuda_graph_bs_decode=[1, 2]))
            self.assertEqual(default["max_running_requests"], 4)
        prompts = self.ids*4
        self.native.engine.generate.return_value = [row(len(p), [8]) for p in prompts]
        _, outputs, stats = call(self.native, prompts, 3, [8], queue=True)
        self.assertEqual((len(outputs), len(stats["usage"])), (8, 8))
        self.native.engine.generate.assert_called_once()
        self.assertEqual(self.native.engine.generate.call_args.kwargs["input_ids"], prompts)
        with self.assertRaises(ValueError):
            call(self.native, self.ids, 3, [8], queue=True)
        with self.assertRaises(ValueError):
            call(self.native, prompts, 3, [8])

    def test_one_call_distinct_stops(self, _):
        self.native.engine.generate.return_value = [row(2, [6, 7, 8]), row(3, [8])]
        _, outputs, info = call(self.native, self.ids, 3, [8])
        self.assertEqual(outputs, [[6, 7, 8], [8]])
        self.assertEqual([x["proposed"] for x in info["usage"]], [0, 0])
        self.native.engine.generate.assert_called_once()
        self.assertEqual(self.native.engine.generate.call_args.kwargs["input_ids"], self.ids)

    def test_native_counts_and_immediate_end(self, _):
        self.native.name = "dspine"
        self.native.engine.generate.return_value = [
            row(2, [8]), row(3, [6, 8], spec_verify_ct=1, spec_num_proposed_drafts=15,
                             spec_num_correct_drafts=0)]
        _, _, info = call(self.native, self.ids, 3, [8])
        self.assertEqual([x["rounds"] for x in info["usage"]], [0, 1])
        self.native.engine.generate.return_value[1]["meta_info"]["spec_verify_ct"] = 0
        with self.assertRaises(ValueError):
            call(self.native, self.ids, 3, [8])

    def test_missing_swapped_cached_or_truncated_rows(self, _):
        for rows in ([row(2, [8])], [row(3, [8]), row(2, [8])],
                     [row(2, [8], cached_tokens=1), row(3, [8])], [row(2, [8]), row(3, [2])]):
            self.native.engine.generate.return_value = rows
            with self.assertRaises(ValueError):
                call(self.native, self.ids, 3, [8])
