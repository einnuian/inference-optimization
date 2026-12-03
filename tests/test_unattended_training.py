import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.cluster.unattended_training import G,NATIVE,PILOT,TARGET,immutable_record,input_data,optimizer_command
from training.candidate_retention import sha_file
from tools.build_training_units import graph


class TrainingGraphTest(unittest.TestCase):
    def setUp(self):
        self.root=Path("/cluster/training")
        self.units=graph(self.root,"1"*40)
        self.byid={u["id"]:u for u in self.units}

    def find(self, name):
        return self.byid["training-"+name+"-"+"1"*8]

    def test_method_dependencies_are_topologically_ordered_and_separate(self):
        seen={"data-10k-screen-11111111","data-qualification-select-11111111",
              "data-qualification-audit-11111111","001-native-kernels-v1"}
        for spec in self.units:
            self.assertTrue(set(spec["requires_units"]) <= seen)
            self.assertNotIn(spec["id"], seen)
            self.assertTrue(spec["produces"])
            seen.add(spec["id"])
        for arm in (*NATIVE,*PILOT):
            pilot=self.find("pilot-"+arm)
            self.assertIn("data-10k-screen-11111111",pilot["requires_units"])
            self.assertIn(self.find("window-"+(arm if arm in NATIVE else "b"))["id"],pilot["requires_units"])
            self.assertFalse(any("parity" in dep for dep in pilot["requires_units"]))
            self.assertGreaterEqual(pilot["min_free_bytes"],32*1024**3)
            if arm.startswith("b-a"):
                for case in ("real","window"):
                    self.assertIn(self.find("refresh-"+case+"-"+arm[2:])["id"],pilot["requires_units"])

    def test_child_commands_full_native_anchor_and_resume(self):
        for name in ("step","restart"):
            df=self.find(name+"-dflash")
            child=next(c for c in df["child_argvs"] if c[2]=="training.train_native")
            self.assertNotIn("--smoke-anchors",child)
            self.assertIn("short-dflash-native512",child[child.index("--run-dir")+1])
            self.assertIn("training.qualification_probe",[c[2] for c in df["child_argvs"]])
        children=[c for c in self.find("step-b")["child_argvs"] if c[2]=="training.train_reserve"]
        self.assertEqual(len(children),2)
        self.assertEqual(children[0]+["--resume"],children[1])

    def test_eligibility_changes_step_schedule_and_requests_equal_exposures(self):
        evidence={"training_eligibility":{"eligible_turns":1030}}
        for arm in (*NATIVE,*PILOT):
            args, exposure=optimizer_command(self.root,arm,Path("/run"),Path("/data"),evidence)
            self.assertEqual(exposure["optimizer_steps_each_method"],4)
            self.assertEqual(exposure["turn_exposures_each_method"],4*G)
            if arm.startswith("b-a"):
                self.assertEqual(args[args.index("--refresh-anchors")+1],arm[3:])
                self.assertEqual(args[args.index("--row-milestone")+1],str(7*1024))

    def test_screened_bytes_and_immutable_registration(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            data=root/"10k"
            data.mkdir()
            for file in ("manifest.json","train.jsonl","validation-selection.jsonl"):
                (data/file).write_text("original")
            evidence={"rung":"10k","status":"passed","target_revision":TARGET,"screened_manifest_sha256":sha_file(data/"manifest.json"),
                      "file_sha256":{f:sha_file(data/f) for f in ("train.jsonl","validation-selection.jsonl")}}
            immutable_record(root/"10k-training-inputs.json",evidence)
            self.assertEqual(input_data(root,data),evidence)
            with self.assertRaises(ValueError):
                immutable_record(root/"10k-training-inputs.json",{"status":"failed"})
            (data/"train.jsonl").write_text("changed")
            with self.assertRaises(ValueError):
                input_data(root,data)

    def test_law_depends_on_plan_and_selector_requires_both_laws(self):
        for arm in PILOT:
            plan=self.find("plan-"+arm)
            laws=[self.find(law+"-"+arm) for law in ("greedy","stochastic")]
            for law in laws:
                self.assertEqual(law["requires_units"],[plan["id"]])
                self.assertEqual(law["child_argvs"][0][2],"training.cluster.planned_selection_child")
            self.assertEqual(self.find("select-"+arm)["requires_units"],[u["id"] for u in laws])


class NativePanelTest(unittest.TestCase):
    def test_preemption_replays_the_registered_panel_and_native_denominators(self):
        from training.train_native import evaluate_panel, native_panel
        class Rows(list):
            sha256="full-export-digest"
        rows=Rows([{"id":str(i),"completion_ids":[1]*(1+i%5)} for i in range(180)])
        indices, registration=native_panel(rows,42,128)
        calls=[]
        def evaluate(row,seed):
            weight=len(row["completion_ids"])-1
            calls.append((row["id"],seed))
            return float(row["id"]), weight, weight
        self.assertIsNone(evaluate_panel(rows,indices,lambda:len(calls)==3,evaluate))
        observed=calls[:]
        calls.clear()
        resumed_indices,resumed_registration=native_panel(rows,42,128)
        self.assertEqual(resumed_registration,registration)
        result=evaluate_panel(rows,resumed_indices,lambda:False,evaluate)
        self.assertEqual(calls[:3],observed)
        self.assertEqual([v[0] for v in calls],registration["native_eligible_ids"])
        expected_denominator=sum(len(rows[i]["completion_ids"])-1 for i in indices)
        expected_numerator=sum(i*(len(rows[i]["completion_ids"])-1) for i in indices)
        self.assertEqual(result["prediction_weight"],expected_denominator)
        self.assertEqual(result["selection_native_loss"],expected_numerator/expected_denominator)
        self.assertEqual(result["selection_turns"],128)
        self.assertLess(result["selection_eligible_turns"],128)
        self.assertEqual(native_panel(rows,42,None),(range(180),None))
