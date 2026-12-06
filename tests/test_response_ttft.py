"""Check first-output timing boundaries with a deterministic logical clock."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from training import reserve_response as response
from training.measure_reserve_responses import summary_totals


class Clock:
    def __init__(self):
        self.now = 100.
        self.reads = []

    def advance(self, seconds):
        self.now += seconds

    def __call__(self, device):
        self.reads.append(self.now)
        return self.now


class Target:
    def __init__(self, clock):
        self.clock = clock
        self.embedding = SimpleNamespace(weight=torch.zeros(1))
        self.calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def __call__(self, **kwargs):
        self.clock.advance(5)
        self.calls += 1
        return SimpleNamespace(logits=torch.tensor([[[1., 0.]]]), past_key_values=object())


class Draft:
    c = SimpleNamespace(active=1)

    def __init__(self, clock, proposal=0):
        self.clock = clock
        self.proposal = proposal
        self.head = self

    def __call__(self, teacher, anchor, position, step, history):
        self.clock.advance(3)
        return torch.zeros(1, 1), torch.tensor([position + 1])

    def propose(self, bank, anchor, mode, generator, eos):
        self.clock.advance(2)
        return torch.tensor([self.proposal]), torch.zeros(1, 2)


class Teacher:
    device = torch.device("cpu")

    def __init__(self, clock):
        self.clock = clock
        self.verifications = 0

    def begin(self, prompt):
        self.clock.advance(5)
        return prompt[-1], len(prompt) - 1

    def verify(self, anchor, ids):
        self.clock.advance(7)
        self.verifications += 1
        return torch.tensor([[1., 0.], [1., 0.]])

    def commit(self, accepted, rejected):
        self.clock.advance(11)
        return None

    def finish(self):
        self.clock.advance(13)


def options(cap, eos=()):
    return dict(cap=cap, mode="greedy", temperature=1., eos=frozenset(eos),
                generator=torch.Generator().manual_seed(42))


class FirstTokenTests(unittest.TestCase):
    def test_qwen_records_selection_after_prefill_once(self):
        for cap, eos, tokens in ((3, (), 3), (1, (), 1), (3, (0,), 1)):
            with self.subTest(cap=cap, eos=eos):
                clock = Clock()
                target = Target(clock)

                def select(*args):
                    clock.advance(1)
                    return 0

                with patch.object(response, "_clock", clock), patch.object(response, "draw", select):
                    result = response.qwen_response(target, [1, 1], **options(cap, eos))
                self.assertEqual(result["ttft_seconds"], 6.)
                self.assertEqual(result["prefill_seconds"], 5.)
                self.assertEqual(result["request_seconds"], 6. * tokens)
                self.assertEqual(result["completion_ids"], [0] * tokens)
                self.assertEqual(target.calls, tokens)
                # Start, prefill, first output, end. Later outputs add no timing synchronization.
                self.assertEqual(len(clock.reads), 4)

    def test_experiment_records_first_verified_block_before_commit_and_cleanup(self):
        for cap, eos, proposal, profile in ((3, (), 0, False), (1, (), 0, False),
                                            (3, (0,), 0, False), (3, (0,), 1, False),
                                            (3, (), 0, True)):
            with self.subTest(cap=cap, eos=eos, proposal=proposal, profile=profile):
                clock = Clock()
                teacher, draft = Teacher(clock), Draft(clock, proposal)
                verify = response.verify_logits

                def verify_and_select(*args):
                    result = verify(*args)
                    clock.advance(1)
                    return result

                with patch.object(response, "_clock", clock), \
                        patch.object(response, "verify_logits", verify_and_select):
                    result = response.reserve_response(draft, teacher, [1, 1],
                                                       **options(cap, eos), profile=profile)
                # Prompt 5 + state preparation 3 + proposals 2 + target 7 + selection 1.
                self.assertEqual(result["ttft_seconds"], 18.)
                self.assertEqual(result["prefill_seconds"], 5.)
                self.assertGreater(result["request_seconds"], result["ttft_seconds"])
                self.assertEqual(len(clock.reads), 3 + 4 * teacher.verifications if profile else 4)
                self.assertEqual(result["completion_ids"][0], 0)

    def test_cuda_clock_synchronizes_before_reading_host_time(self):
        order = []
        with patch.object(response.torch.cuda, "synchronize", side_effect=lambda device: order.append("sync")), \
                patch.object(response, "perf_counter", side_effect=lambda: order.append("read") or 7.):
            self.assertEqual(response._clock(torch.device("cuda")), 7.)
        self.assertEqual(order, ["sync", "read"])

    def test_first_token_summary_uses_requests_and_nearest_rank_percentile(self):
        records = [dict(mode="greedy", arm="reserve", committed_tokens=index * 100,
                        prefill_seconds=.1, decode_seconds=30., request_seconds=30.1,
                        ttft_seconds=float(index)) for index in range(1, 21)]
        result = summary_totals(records, 1)["greedy"]["reserve"]
        self.assertEqual(result["ttft_requests"], 20)
        self.assertEqual(result["ttft_mean_seconds"], 10.5)
        self.assertEqual(result["ttft_median_seconds"], 10.5)
        self.assertEqual(result["ttft_p95_seconds"], 19.)
        single = summary_totals(records[:1], 1)["greedy"]["reserve"]
        self.assertEqual(single["ttft_mean_seconds"], 1.)
        self.assertEqual(single["ttft_median_seconds"], 1.)
        self.assertEqual(single["ttft_p95_seconds"], 1.)

    def test_historical_records_keep_first_token_metrics_unmeasured(self):
        records = [dict(mode="greedy", arm="qwen", committed_tokens=2,
                        prefill_seconds=.1, decode_seconds=.2, request_seconds=.3)]
        result = summary_totals(records, 1)["greedy"]["qwen"]
        self.assertEqual(result["ttft_requests"], 0)
        for key in ("ttft_mean_seconds", "ttft_median_seconds", "ttft_p95_seconds"):
            self.assertIsNone(result[key])


if __name__ == "__main__":
    unittest.main()
