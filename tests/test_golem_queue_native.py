"""Exercise both native queue orders and replay the saved SGLang evidence on CPU."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from training.candidate_retention import write_json
from training.reuse import golem_queue_native as queue
from training.reuse.artifacts import digest
from training.reuse.packet_joint import unpack


class NativeQueue(TestCase):
    def setUp(self):
        self.data = dict(profile="dspine-depth", mirrored=True, count=24, workload="gsm8k",
                         labels=[str(i) for i in range(8, 32)], inputs=[[i] for i in range(24)],
                         warm=[[51], [52]], cap=2048, eos=[99], paths=dict(target="base", dspine="draft"))
        self.out = Path(self.enterContext(TemporaryDirectory()))
        write_json(self.out/"requests.json", self.data)
        self.enterContext(mock.patch.object(queue.native_panel, "device_info", side_effect=lambda gpu: {}))
        self.enterContext(mock.patch.object(queue.native_engine, "check_plugin", return_value={}))
        self.enterContext(mock.patch.object(queue.group_native.torch.cuda, "synchronize"))
        self.enterContext(mock.patch.dict("os.environ", HPML_KERNEL_SHA="a"*64))
        self.engine = mock.Mock()
        self.enterContext(mock.patch.dict("sys.modules", sglang=SimpleNamespace(Engine=self.engine)))
        self.engine.return_value.generate.side_effect = self.generate

    def generate(self, input_ids, rid, sampling_params):
        single = isinstance(rid, str)
        rows = []
        for prompt, key in zip([input_ids] if single else input_ids, [rid] if single else rid, strict=True):
            meta = dict(id=key, prompt_tokens=len(prompt), completion_tokens=2, e2e_latency=.1)
            if "speculative_algorithm" in self.engine.call_args.kwargs:
                meta.update(spec_verify_ct=1, spec_num_proposed_drafts=15, spec_num_correct_drafts=0)
            rows.append(dict(output_ids=[prompt[0], 99], meta_info=meta))
        return rows[0] if single else rows

    def measure(self, method, phase):
        queue.run(SimpleNamespace(method=method, phase=phase, out=self.out, gpu="L40S", plan_sha=digest(self.data)))
        return unpack(self.out/method/f"phase-{phase}", digest(self.data))

    def test_single_wave_in_both_orders(self):
        for method in ("sglang/target", "sglang/dspine"):
            for phase in (0, 1):
                with self.subTest(method=method, phase=phase):
                    self.engine.reset_mock()
                    info, rows, checks = self.measure(method, phase)
                    queue.validate(self.data, method, phase, rows, checks)
                    self.assertEqual(info["options"]["max_running_requests"], 4)
                    self.engine.return_value.shutdown.assert_called_once_with()
                    calls = self.engine.return_value.generate.call_args_list
                    prompts = self.data["inputs"][::-1] if phase else self.data["inputs"]
                    self.assertEqual([c.kwargs["input_ids"] for c in calls],
                                     [[51], [52], [[51], [52], [51, 52], [52, 51]],
                                      queue.warmups(self.data["warm"])[-1], prompts])
                    self.assertEqual([c.kwargs["sampling_params"]["max_new_tokens"] for c in calls],
                                     [64, 64, 64, 64, 2048])
                    self.assertEqual(rows[0]["inputs"], digest(prompts))
                    self.assertEqual(rows[0]["ids"], [p+[99] for p in prompts])

    def test_rejects_corrupted_evidence(self):
        method = "sglang/dspine"
        _, rows, checks = self.measure(method, 0)

        def reject(sample, warm):
            with self.assertRaises(ValueError):
                queue.validate(self.data, method, 0, sample, warm)

        reject([], checks)
        reject(rows*2, checks)
        reject(rows, checks[:-1])
        reject(rows, checks[::-1])
        for field, value in (("phase", False), ("phase", 1), ("method", "sglang/target"),
                             ("indices", list(reversed(range(24)))), ("indices", [False, *range(1, 24)]),
                             ("inputs", digest(self.data["inputs"][::-1])), ("seconds", float("inf")),
                             ("seconds", True), ("seconds", 0), ("internal_first", [1.]*24),
                             ("internal_elapsed", [float("nan")]*24), ("usage", []), ("ids", [[99]]*23)):
            with self.subTest(field=field, value=value):
                reject([{**rows[0], field: value}], checks)
        for change in (dict(rounds=True), dict(proposed=14), dict(accepted=16), dict(rounds=0, proposed=0)):
            damaged = deepcopy(rows)
            damaged[0]["usage"][-1].update(change)
            reject(damaged, checks)
        for invalid in ([1]*2048, [99, 99], [3], [True, 99], [151936, 99]):
            damaged = deepcopy(rows)
            damaged[0]["ids"][-1] = invalid
            reject(damaged, checks)
        damaged = deepcopy(checks)
        damaged[-1]["ids"][-1] = [1]*64+[99]
        reject(rows, damaged)

    def test_changed_prompt_during_startup(self):
        changed = deepcopy(self.data)
        changed["inputs"][1][0] = 28
        write_json(self.out/"requests.json", changed)
        with self.assertRaisesRegex(ValueError, "before native startup"):
            self.measure("sglang/target", 0)
        self.engine.assert_not_called()

    def test_reordered_response_closes_engine_without_completion(self):
        def reorder(**kwargs):
            result = self.generate(**kwargs)
            return result[::-1] if kwargs["sampling_params"]["max_new_tokens"] == 2048 else result

        self.engine.return_value.generate.side_effect = reorder
        with self.assertRaisesRegex(ValueError, "reordered"):
            self.measure("sglang/target", 1)
        self.engine.return_value.shutdown.assert_called_once_with()
        self.assertFalse((self.out/"sglang/target/phase-1/complete.json").exists())
