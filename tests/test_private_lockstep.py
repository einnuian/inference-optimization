"""Check every committed pilot prefix and reject missing parity evidence."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from test_golem_study import Clock
from test_golem_tiles import fixture, simulate
from test_packet_decode import Script
from training.reuse import golem_tiles as tiles, private_graph, private_lockstep, wide_graph


class Lockstep(TestCase):
    graph = private_graph

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        with patch.object(tiles, "ReplayClock", Clock):
            run = simulate(self.folder, 4, self.graph)
        self.audit = run["audits"][0]
        self.rows = run["rows"]
        self.data, self.engines, self.prompts = fixture(4, self.graph)

    def replay(self):
        return private_lockstep.check(self.engines, self.prompts, [Script(31) for _ in range(4)],
                                      self.data["cap"], set(self.data["eos"]), self.audit)

    def test_all_live_rounds_and_missing_evidence(self):
        candidate = self.engines[self.graph.VARIANTS[1]]
        with patch.object(candidate, "verify", wraps=candidate.verify) as verify:
            receipt = self.replay()
        self.assertEqual([[b.owner for b in call.args[0]] for call in verify.call_args_list],
                         [row["owners"] for row in receipt["rounds"]])
        private_lockstep.validate(self.data["inputs"], self.audit, receipt)
        self.assertEqual(len(receipt["rounds"]), max(map(len, self.audit["events"])))
        self.assertEqual(receipt["rounds"][0]["owners"], [0, 1, 2, 3])
        self.assertLess(len(receipt["rounds"][-1]["owners"]), 4)
        for change in (lambda r: r["rounds"].pop(), lambda r: r["byte_checks"].pop(),
                       lambda r: r["rounds"][0]["prefixes"].__setitem__(2, 1)):
            other = deepcopy(receipt)
            change(other)
            with self.assertRaises(ArithmeticError):
                private_lockstep.validate(self.data["inputs"], self.audit, other)

    def test_score_requires_complete_pilot_replay(self):
        args = NS(out=self.folder, root="root", study="panel")
        items = [NS(index=i, gold=i) for i in range(32)]
        data = dict(self.data, pilot_lockstep=True)
        evidence = self.folder/"lockstep.json"
        with (patch("transformers.AutoTokenizer.from_pretrained"),
              patch.object(tiles, "verified", return_value=items),
              patch.object(tiles, "grade", return_value="correct")):
            with self.assertRaises(FileNotFoundError):
                tiles.score(args, data, self.rows)
            receipt = self.replay()
            tiles.write_json(evidence, receipt)
            result = tiles.score(args, data, self.rows)
            self.assertEqual(result["files"]["lockstep.json"], tiles.sha_file(evidence))
            self.assertEqual(result["lockstep_rounds"], len(receipt["rounds"]))
            receipt["rounds"].pop()
            tiles.write_json(evidence, receipt)
            with self.assertRaises(ArithmeticError):
                tiles.score(args, data, self.rows)

    def test_corrupt_compaction(self):
        bank = self.engines[self.graph.VARIANTS[1]].banks[2]
        commit = bank.commit

        def corrupt(*args):
            commit(*args)
            bank.storage[..., 0, :].add_(1)

        with patch.object(bank, "commit", corrupt), self.assertRaisesRegex(ArithmeticError, "Committed KV"):
            self.replay()


class WideLockstep(Lockstep):
    graph = wide_graph

    def test_reject_invalid_pairs(self):
        base, wide = self.engines.values()
        for engines in (dict(baseline=base), dict(wide=wide, baseline=base),
                        dict(baseline=base, other=wide), dict(self.engines, grouped=wide)):
            with patch.object(self, "engines", engines), self.assertRaises(ValueError):
                self.replay()

    def test_reject_hidden_drift_after_first_round(self):
        wide = self.engines["wide"]
        verify = wide.verify

        def corrupt(blocks):
            outputs = verify(blocks)
            if len(blocks) < 4:
                outputs[0].hidden_states[-1].add_(1)
            return outputs

        with patch.object(wide, "verify", corrupt), self.assertRaisesRegex(ArithmeticError, "hidden state"):
            self.replay()
