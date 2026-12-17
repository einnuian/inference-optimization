"""Protect the anchor boundary and the registered first-choice comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact import Frozen, TOY
from training.candidate_retention import sha_file, write_json
from training.reuse import branch_confirm as trial
from training.reuse.artifacts import digest
from training.reuse.compact import Compact, CompactDraft


class Cache:
    def __init__(self):
        self.n = 0

    def get_seq_length(self):
        return self.n

    def crop(self, n):
        assert n <= self.n
        self.n = n


class Teacher:
    def __init__(self):
        self.calls = []

    def get_output_embeddings(self):
        return lambda x: x

    def model(self, input_ids, past_key_values=None, **_):
        self.calls.append(input_ids[0].tolist())
        memory = Cache() if past_key_values is None else past_key_values
        memory.n += input_ids.shape[1]
        x = torch.nn.functional.one_hot((input_ids+1) % 17, 17).float()
        return SimpleNamespace(last_hidden_state=x, hidden_states=[x]*36, past_key_values=memory)


class TestConfirm(TestCase):
    def test_streaming_only_sees_confirmed_tokens(self):
        t = Teacher()
        frame = trial.streamed(t, [1, 4, 2], 7, {5})
        self.assertEqual(t.calls, [[1, 4], [2], [3], [4]])
        self.assertEqual(frame["greedy"], [3, 4, 5])
        self.assertEqual(frame["previous"].tolist(), [2])
        self.assertEqual([f.shape[0] for f in frame["memory"]], [2]*3)
        with self.assertRaises(ValueError):
            trial.streamed(t, [1], 2, {5})

    def test_earlier_mismatch_does_not_supply_later_inputs(self):
        row = dict(id="one", group_id="g", prompt_ids=[12, 3], completion_ids=[5, 2, 3, 5, 6])
        spec = dict(index=0, cut=1, limit=4, prefix=digest([12, 3, 5]),
                    turn=digest("one"), group=digest("g"))
        for following in ([2, 3, 5, 6], [6, 7, 8, 9]):
            row["completion_ids"][1:] = following
            for f in trial.frames(Teacher(), row, spec, {8}):
                self.assertEqual(f["greedy"], [6, 7, 8])
                self.assertEqual(f["previous"].tolist(), [5])
                self.assertEqual(len(f["memory"][0]), 2)
        for k in ("prefix", "group", "turn", "limit"):
            with self.assertRaises(ValueError):
                trial.frames(Teacher(), row, dict(spec, **{k: 0}), {8})

    @torch.inference_mode()
    def test_recorded_and_streamed_share_each_fitted_model(self):
        torch.manual_seed(12)
        target = Frozen()
        models = {name: Compact(TOY).eval() for name in trial.MODELS}
        drafts = {name: CompactDraft(m, target, "fresh") for name, m in models.items()}
        frame = dict(memory=[torch.randn(4, TOY.target) for _ in TOY.taps],
                     previous=torch.tensor([2]), greedy=[4, 5, 7, 9])
        other = dict(frame, greedy=[4, 5, 8])
        rows = trial.per_case(1, (frame, other), models, drafts)
        self.assertEqual(len(rows), 24)
        self.assertEqual({(x["common"], x["same_reference"]) for x in rows}, {(2, 0)})
        for x, y in zip(rows[:12], rows[12:], strict=True):
            self.assertEqual((x["seed"], x["model"], x["first_rank"]), (y["seed"], y["model"], y["first_rank"]))
            self.assertEqual((x["length"], y["length"]), (4, 3))
            self.assertEqual((x["protocol"], y["protocol"]), trial.PROTOCOLS)
            self.assertTrue({"ids", "greedy", "memory", "prefix", "turn"}.isdisjoint(x))
        with self.assertRaises(ValueError):
            trial.per_case(1, (frame, dict(frame, greedy=[4])), models, drafts)

    def test_locked_group_checksums_and_source(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cases, plan = [dict(prefix="p")], dict(register=trial.REGISTER)
            write_json(root/"members.json", cases)
            write_json(root/"panel.json", dict(plan, release=trial.LOCK_RELEASE, members=sha_file(root/"members.json")))
            sha = sha_file(root/"panel.json")
            with patch.object(trial, "freeze", return_value=(plan, cases)):
                self.assertEqual(trial.locked(root, root, root, sha), (plan, cases))
                with self.assertRaises(ValueError):
                    trial.locked(root, root, root, "0"*64)
                (root/"members.json").write_text("[]")
                with self.assertRaises(ValueError):
                    trial.locked(root, root, root, sha)
