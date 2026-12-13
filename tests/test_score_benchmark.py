"""Pair each accelerated request with ordinary Qwen and its own source checkpoint."""
from copy import deepcopy
from unittest import TestCase
import torch

from test_compact import TOY
from test_history_benchmark import Model
from training.reuse import score_benchmark as bench
from training.reuse.artifacts import digest
from training.reuse.compact import Compact
from training.reuse.continuation import Continuation
from training.reuse.joint import check_adapters
from training.reuse.native_panel import controlled_methods
from training.reuse.native_score import reference, validate_run
from training.reuse.score_memory import ARMS, ScoreMemory


class ModelWithLast(Model):
    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        result.hidden_states = (*result.hidden_states, result.last_hidden_state)
        return result


class ScoreBenchmarkTests(TestCase):
    @torch.inference_mode()
    def test_paired_and_native_controls(self):
        torch.manual_seed(19)
        net = ModelWithLast().eval().bfloat16()
        decoder = deepcopy(net)
        models = {"compact": Compact(TOY), "compact-read": Continuation("same-row", TOY)}
        models.update({k: ScoreMemory(k, TOY) for k in ARMS})
        models["scores"].gate.weight.normal_()
        for m in models.values():
            m.bfloat16().eval().requires_grad_(False)
        methods, info = bench.prepare(models, decoder, net, capture=False)
        labels = controlled_methods("scores")
        self.assertEqual(len(labels), 27)
        self.assertEqual(list(methods), labels[2:-1])
        warm = [("A", torch.tensor([[3, 4, 5, 3]])), ("B", torch.tensor([[4, 4, 4]]))]
        for (name, policy), (target, _) in methods.items():
            self.assertIs(target, net if policy == "native" else decoder)
            ref = "target/hf" if policy == "native" else "target/serial"
            self.assertEqual(reference(name+"/"+policy), ref)
        live = methods[bench.REUSE, bench.TREE][1]
        propose = live.propose
        captured = []

        def remember(*args):
            output = propose(*args)
            captured.append((live.refiner.tree, live.refiner.grid))
            return output

        live.propose = remember
        info["paired"] = bench.check(methods, warm)
        self.assertIs(captured[-1][0], live.refiner.tree)
        self.assertIs(captured[-1][1], live.refiner.grid)
        bench.validate(info, TOY)
        self.assertEqual(len(check_adapters(methods, warm)), 14)
        for key, wrong in (("projection_bytes", 0), ("history_bytes", 1), ("paired", [])):
            with self.assertRaises(ValueError):
                bench.validate(dict(info, **{key: wrong}), TOY)

    @torch.inference_mode()
    def test_one_policy_and_shared_trial_use_the_same_models_and_proposals(self):
        torch.manual_seed(28)
        net = ModelWithLast().eval().bfloat16()
        decoder = deepcopy(net)
        models = {"compact": Compact(TOY), "compact-read": Continuation("same-row", TOY)}
        models.update({key: ScoreMemory(key, TOY) for key in ARMS})
        models["scores"].gate.weight.normal_()
        for m in models.values():
            m.bfloat16().eval().requires_grad_(False)
        full, _ = bench.prepare(models, decoder, net, capture=False)
        warm = [("a", torch.tensor([[3, 9, 4, 2, 8]]))]
        prefix = warm[0][1]
        n = prefix.shape[1]
        reference = decoder(prefix, decoder.all_pos[None, :n], decoder.make_cache(), True, True, logits_to_keep=1)
        ids = torch.cat([prefix, reference.logits[:, -1].argmax(-1, keepdim=True)], 1)
        for (name, p), (engine, existing) in full.items():
            source = models[bench.SOURCES[name]]
            target, single = bench.policy(name, p, source, decoder, net)
            self.assertIs(target, engine)
            self.assertIs(single.model, existing.model)
            self.assertIs(type(single), type(existing))
            if name == bench.REUSE:
                self.assertNotEqual(single.cache.scores.data_ptr(), existing.cache.scores.data_ptr())
            results = []
            for runner in (existing, single):
                runner.begin(ids, reference, None, n)
                block, _ = runner.propose(ids, n)
                results.append(bench.explicit(block.ids, runner.refiner.tree) if p == bench.TREE
                               else block.ids[0].tolist())
            self.assertEqual(*results, msg=(name, p))
        for key, p, src in ((bench.FOLDED, "native", "compact"), (bench.REUSE, bench.TREE, "original"),
                            (bench.NAMES["original"], "fresh", "scores")):
            with self.assertRaises(ValueError):
                bench.policy(key, p, models[src], decoder, net)
        with self.assertRaises(ValueError):
            bench.policy("compact", bench.CHAIN, models["compact"], decoder, net, projection=object())

    def test_checkpoint_and_check_receipts(self):
        labels = controlled_methods("scores")
        weights = {k: bench.EARLY[k][-1] for k in bench.BASES}
        weights.update({bench.NAMES[k]: str(i)*64 for i, k in enumerate(ARMS)})
        data = dict(profile="scores", paths={"target": "/a/b"}, students=weights,
                    paired="d"*64, training="c"*64)
        info = dict(method="controlled", requests=digest(data), target="b", weights=weights)
        paired = [dict(method=k, same=7, common=29) for k in (bench.FOLDED, bench.REUSE)]*2
        c = bench.Config()
        checks = dict(projection_bytes=2*c.vocab*c.width, history_bytes=(2*c.vocab+20)*c.window,
                      score_seconds=1., base_seconds=.5, paired=paired)
        cert = dict(scores=checks, outputs={"/".join(m): ["a", "b"] for m in labels},
                    widths=[1, 2], routes=[1]*8, attention32=[1], truncation=[], temperature=[])
        cert["outputs"]["compact-scores/native"] = ["a", "c"]
        validate_run(data, "controlled", info, cert)
        with self.assertRaises(ValueError):
            bench.hashes(dict(data, students=dict(weights, compact="5"*64)))
        cert["outputs"]["compact-cached/graph-7"] = ["a", "c"]
        with self.assertRaises(ValueError):
            validate_run(data, "controlled", info, cert)

    def test_reject_changed_serial_tokens_and_trace(self):
        labels = controlled_methods("scores")
        records = {"/".join(m): {(r, 0): dict(ids=[4], rounds=1, accepted=1, trace="c"*64)
                                 for r in (0, 1)} for m in labels}
        records["compact/native"][0, 0]["ids"] = [11]
        bench.validate_records(records, 1)
        for method, field, change in (("compact-cached/graph-7", "trace", "d"*64),
                                      ("compact-scores/fresh", "rounds", 2),
                                      ("compact-folded/graph-7", "ids", [3])):
            wrong = deepcopy(records)
            wrong[method][1, 0][field] = change
            with self.assertRaises(ValueError):
                bench.validate_records(wrong, 1)
