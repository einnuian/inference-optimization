"""Exercise the mirrored queue with CPU verification and corrupt its replay evidence."""
from copy import deepcopy
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from test_golem_study import group, preflight
from test_packet_decode import Script, system
from training.reuse import golem_queue_controlled as study
from training.reuse.artifacts import digest, read
from training.reuse.golem_study import BASE, BATCHED, METHODS, SERIAL, read_rows
from training.reuse.pilot import append
from training.reuse.queue_decode import run as decode


def plan():
    indices = list(range(24))
    return dict(count=24, slots=4, mirrored=True, profile="dspine-depth", workload="gsm8k",
                cap=2048, eos=[32], labels=list(map(str, range(8, 32))),
                inputs=[[i] for i in indices], warm=[[2], [3]], methods=list(METHODS),
                layouts={k: list(v) for k, v in METHODS.items()},
                waves=[indices, indices[::-1]], controlled_order=[list(METHODS), list(reversed(METHODS))])


def qualified(ids):
    checks = preflight()
    for row in checks["warm"].values():
        row["ids"] = digest(ids)
    return checks


def synthetic(data, inputs, widths, audit):
    stop = data["eos"][0]
    width = widths[0]
    guesses = list(range(200, 200+width-1))
    event = [width-1, 0, 1, 0]
    if audit:
        event.extend([guesses, [stop]*width, list(range(width-1))])
    rounds, admitted, first, done, owners = [], [], [], [], []
    for i in range(len(inputs)):
        step, owner = divmod(i, 4)
        start = 20*step
        if owner == 0:
            rounds.append([min(4, len(inputs)-i), width, start+9, start+15])
        admitted.append([step, start+2*owner])
        first.append(start+2*owner+1)
        done.append(start+10+owner)
        owners.append(owner)
    return dict(owners=owners, admitted=admitted, first=first, done=done, seconds=rounds[-1][-1]+1,
                rounds=rounds, ids=[[100+i, stop] for i in inputs], steps=[[event] for _ in inputs])


def fixture(folder, data):
    """Return two tokens per request with one verification per occupied slot."""
    def scripted(engine, inputs, states, mode, widths, cap, eos, *, audit, group):
        return synthetic(data, inputs, widths, audit)

    checks = qualified([[100+i, data["eos"][0]] for i in range(4)])
    with patch.object(study.queue_decode, "run", scripted), patch("builtins.print"):
        drafts, eos = dict.fromkeys(METHODS), set(data["eos"])
        checks["queue_warm"] = study.warmup(None, data, list(range(4)), drafts, eos, group)
        study.evaluate(folder, None, data, list(range(24)), drafts, eos, group)
    rows = read_rows(folder/"timing.jsonl")
    return rows, dict(checks, **study.reconcile(folder, data, rows))


class TestControlledQueue(TestCase):
    def test_scripted_queue_and_order(self):
        data = plan()
        engine, _ = system()
        engine.capacity = study.CAPACITY
        data["inputs"] = [[i] for i in range(8, 32)]
        states = [Script(31) for _ in range(4)]
        drafts = {SERIAL: [None]*4, BASE: states, BATCHED: states}
        calls = []

        def cpu(engine, batch, drafts, mode, widths, cap, eos, **kwargs):
            calls.append((len(batch), cap, kwargs["audit"], kwargs["group"]))
            return decode(engine, batch, drafts, mode, widths, cap, eos, **kwargs,
                          clock=count(1).__next__, sync=lambda: None)

        with TemporaryDirectory() as tmp, patch.object(study.queue_decode, "run", cpu), patch("builtins.print"):
            folder = Path(tmp)
            info = dict(method="controlled")
            args = SimpleNamespace(root=folder)
            prepared = engine, drafts, group, qualified([list(range(i+1, 33)) for i in (2, 3, 3, 2)])
            with (patch.object(study, "source"), patch.object(study, "torch") as runtime,
                  patch.object(study, "begin", return_value=(data, folder, info)),
                  patch.object(study.golem_study, "prepare", return_value=prepared) as setup):
                runtime.tensor.side_effect = lambda x, device: torch.tensor(x)
                runtime.cat.side_effect = torch.cat
                runtime.cuda.max_memory_allocated.side_effect = [1000, 2000]
                study.run(args, data)
            self.assertEqual([p.tolist() for p in setup.call_args.args[2]], [[[2]], [[3]], [[2, 3]], [[3, 2]]])
            self.assertEqual((info["setup_peak"], info["evaluation_peak"]), (1000, 2000))
            groups = [None, None, group, group, None, None]
            self.assertEqual(calls, [(24, 64, False, g) for g in groups[:3]]
                             + [(24, 2048, False, g) for g in groups] + [(1, 2048, True, None)]*24
                             + [(24, 2048, True, g) for g in groups])
            rows = read_rows(folder/"timing.jsonl")
            checks = read(folder/"checks.json")
            study.validate(folder, data, rows, checks)
            self.assertEqual(len(checks["traces"]), 6)
            self.assertEqual(rows[0]["ids"], [list(range(i+1, 33)) for i in range(8, 32)])
            self.assertEqual(rows[3]["ids"], rows[0]["ids"][::-1])
            self.assertTrue(all(row["admitted"][-1][0] > 0 for row in rows))

    def test_warmup_changes(self):
        data = plan()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows, checks = fixture(folder, data)
            warm = checks["queue_warm"]
            for changed in (warm[:2], warm[::-1], [{**warm[0], "inputs": "a"*64}]+warm[1:]):
                with self.assertRaises(ValueError):
                    study.validate(folder, data, rows, {**checks, "queue_warm": changed})
            with self.assertRaisesRegex(ArithmeticError, "warmup"):
                study.validate(folder, data, rows, {**checks, "warm": preflight()["warm"]})
            for i in (0, 23):
                altered = deepcopy(checks)
                altered["queue_warm"][2]["ids"][i][0] += 1
                with self.assertRaisesRegex(ArithmeticError, "warmup"):
                    study.validate(folder, data, rows, altered)
            immediate = qualified([[32]]*4)
            immediate["queue_warm"] = [
                dict(row, ids=[[32]]*24, owners=[0]*24, rounds=[], steps=[[]]*24, seconds=49,
                     first=list(range(1, 49, 2)), done=list(range(1, 49, 2)),
                     admitted=[[0, t] for t in range(0, 48, 2)]) for row in warm]
            with self.assertRaisesRegex(ValueError, "refill"):
                study.validate_warmup(data, immediate)

    def test_timing_changes(self):
        data = plan()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows, checks = fixture(folder, data)
            study.validate(folder, data, rows, checks)
            for key, value in (("inputs", "b"*64), ("method", BASE), ("phase", False),
                               ("indices", [False]+list(range(1, 24)))):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    study.validate(folder, data, [{**rows[0], key: value}]+rows[1:], checks)
            for changed in (rows[:-1], rows+[rows[-1]], rows[::-1]):
                with self.assertRaises(ValueError):
                    study.validate(folder, data, changed, checks)
            altered = deepcopy(rows)
            altered[-1]["ids"][0][0] = 88
            with self.assertRaisesRegex(ArithmeticError, "tokens"):
                study.validate(folder, data, altered, checks)
            altered = deepcopy(rows)
            altered[3]["steps"][0][0][1] = 1
            with self.assertRaisesRegex(ArithmeticError, "acceptance"):
                study.validate(folder, data, altered, checks)
            altered = deepcopy(rows)
            altered[2]["admitted"][4][0] = 2
            with self.assertRaisesRegex(ValueError, "refill"):
                study.validate(folder, data, altered, checks)

    def test_replay_changes(self):
        data = plan()
        for filename, field, message in (("single.jsonl", "ids", "tokens"), ("paths.jsonl", "ids", "tokens"),
                                         ("paths.jsonl", "steps", "hashes")):
            with self.subTest(filename=filename, field=field), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                rows, checks = fixture(folder, data)
                path = folder/filename
                replay = read_rows(path)
                if field == "ids":
                    replay[0]["ids"][0][0] += 1
                else:
                    replay[1]["steps"][0][0][4][-1] += 1
                with path.open("w") as stream:
                    for row in replay:
                        append(stream, row)
                with self.assertRaisesRegex(ArithmeticError, message):
                    study.validate(folder, data, rows, checks)

    def test_plan_and_qualification(self):
        data = plan()
        for key, value in (("warm", [[1]*386, [2]]), ("slots", 3), ("cap", 64), ("eos", []),
                           ("controlled_order", [list(METHODS)]*2), ("waves", data["waves"][::-1]),
                           ("labels", list(map(str, range(24)))), ("inputs", [[False]]*24),
                           ("inputs", [[1]]*24)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.schedule({**data, key: value})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows, checks = fixture(folder, data)
            with self.assertRaises(ValueError):
                study.validate(folder, data, rows, {**checks, "groups": []})
            checks["traces"][1]["full"] = "a"*64
            with self.assertRaisesRegex(ArithmeticError, "hashes"):
                study.validate(folder, data, rows, checks)
