import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.train_native import ValidationProgress,evaluate_panel
from tools.build_native_study_units import specs


class NativeStudyTests(unittest.TestCase):
    def test_atomic_validation_resume_continues_from_exact_next_turn(self):
        rows=[{"id":str(i),"completion_ids":[1]*(i%4+1)} for i in range(333)]
        indices=range(len(rows))
        def evaluate(row,seed):
            weights=len(row["completion_ids"])-1
            return seed%89+.1, weights, weights
        expected=evaluate_panel(rows,indices,lambda:False,evaluate)
        with TemporaryDirectory() as name:
            path=Path(name)/"progress.json"
            identity={"candidate_sha256":"weights","selection_sha256":"all source rows","panel_order":"ordered"}
            gate=ValidationProgress(path,identity)
            ticks=iter([False]*193+[True])
            self.assertIsNone(evaluate_panel(rows,indices,lambda:next(ticks),evaluate,gate))
            self.assertEqual(json.loads(path.read_text())["state"][0],193)
            called=[]
            def resume(row,seed):
                called.append(int(row["id"]))
                return evaluate(row,seed)
            self.assertEqual(evaluate_panel(rows,indices,lambda:False,resume,gate),expected)
            self.assertEqual(min(called),193)
            self.assertEqual(evaluate_panel(rows,indices,lambda:True,None,gate),expected)
            with self.assertRaises(ValueError):
                ValidationProgress(path,{**identity,"candidate_sha256":"changed"}).load(len(rows))

    def test_four_independent_native_study_gates(self):
        units=specs(Path("/cluster/root"),"a"*40,"b"*40,"c"*40)
        self.assertEqual(len(units),8)
        for gate,train in zip(units[::2],units[1::2]):
            self.assertEqual(gate["lane"],"cpu")
            self.assertEqual(train["lane"],"gpu")
            self.assertEqual(len(gate["requires_units"]),1)
            self.assertIn(gate["id"],train["requires_units"])
            self.assertIn("data-100k-screen-cccccccc",train["requires_units"])
            self.assertNotIn("b-a",str(train["requires_units"]))

    def test_gate_requires_two_finite_curves_and_exact_pilot_bytes(self):
        import hashlib
        from unittest.mock import patch
        from training.cluster.study_training import native_pilot
        from training.cluster.unattended_training import TARGET
        from training.candidate_retention import sha_file
        with TemporaryDirectory() as name:
            root=Path(name)
            pilot=root/"study-v1/10k/eagle3-s42"
            pilot.mkdir(parents=True)
            def write(file,data):
                (pilot/file).write_text(json.dumps(data))
            ids=[str(i) for i in range(128)]
            eligible={"eligible_turns":512}
            sig={"total_steps":2,"teacher_revision":TARGET,"method":"eagle3","native_validation_panel":{"ordered_ids":ids},
                 "global_batch":512,"epochs":2,"seed":42,"training_eligibility":eligible,"train_turns":512}
            write("run.json",sig)
            write("execution-plan.json",{"validation_panel":{"ids":ids}})
            events=[]
            for epoch in (1,2):
                metric={"epoch":epoch,"candidate":f"epoch-{epoch:02d}.pt","selection_turns":128,
                        "prediction_weight":300,"selection_native_loss":1/epoch}
                events.append({"step":epoch,"native_loss":1/epoch,"grad_norm":1,"lr":.01,
                     "training_work":{"turn_exposures":512,"teacher_token_rows":1024,"supervised_prediction_rows":700},
                     "gpu_training_timing":[{"training_step_wall_seconds":12,"kernel_busy_seconds":None}]})
                write(f"epoch-{epoch:02d}.json",metric)
            (pilot/"optimizer-work.jsonl").write_text("".join(json.dumps(x)+"\n" for x in events))
            write("selected.json",metric)
            (pilot/"epoch-02.pt").write_bytes(b"weights")
            write("training-complete.json",{"status":"passed","arm":"eagle3","source_commit":"e"*40,
                  "teacher_revision":TARGET,"optimizer":{"checkpoint_step":2},"signature_sha256":sha_file(pilot/"run.json"),
                  "plan_sha256":sha_file(pilot/"execution-plan.json"),"candidate":"epoch-02.pt","selection":metric,
                  "sha256":sha_file(pilot/"epoch-02.pt")})
            with patch("training.cluster.study_training.input_data",return_value={"training_eligibility":eligible}):
                receipt=native_pilot(root,"eagle3","e"*40)
                self.assertEqual(len(receipt["epochs"]),2)
                self.assertEqual(receipt["work"]["totals"]["turn_exposures"],1024)
                for variant in ("inert", "bad_clock"):
                    modified=json.loads(json.dumps(events))
                    for v in modified:
                        if variant=="inert":
                            v["grad_norm"]=0.
                        else:
                            v["gpu_training_timing"][0]["training_step_wall_seconds"]=float("nan")
                    (pilot/"optimizer-work.jsonl").write_text("".join(json.dumps(x)+"\n" for x in modified))
                    with self.assertRaises(ValueError):
                        native_pilot(root,"eagle3","e"*40)
                (pilot/"optimizer-work.jsonl").write_text("".join(json.dumps(x)+"\n" for x in events))
                write("epoch-01.json",{**metric,"epoch":1,"selection_native_loss":float("nan")})
                with self.assertRaises(ValueError):
                    native_pilot(root,"eagle3","e"*40)
