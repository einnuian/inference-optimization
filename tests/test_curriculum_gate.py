import copy
from pathlib import Path
import unittest
from training.cluster.curriculum_gate import CAPS,PANELS,gate,measure_command
from tools.build_curriculum_gate_units import specs


class CurriculumGateTests(unittest.TestCase):
    def panel(self):
        def row(lower0,lower1):
            return {"first_round_accepted_difference":{"ci95":[lower0,.2]},
                    "committed_throughput_relative_difference":{"ci95":[lower1,.1]}}
        panels={name:{f"a{i}=>a{j}":row(-.01,-.01) for i in CAPS for j in CAPS if i!=j} for name in PANELS}
        panels["terminal"].update({f"initial=>a{i}":row(.01,-.02) for i in CAPS})
        return {axis:{law:copy.deepcopy(panel) for law in ("greedy","stochastic","pooled_diagnostic")} for axis,panel in panels.items()}

    def test_requires_matched_rows_joint_and_learning(self):
        p=self.panel()
        work={f"a{c}":{"warmup":{"totals":{"supervised_prediction_rows":c*100,"teacher_token_rows":55}}} for c in CAPS}
        self.assertEqual(gate(p,work)["eligible_refresh_anchor_cap"],8)
        work["a32"]["warmup"]["totals"]["supervised_prediction_rows"]=170
        self.assertEqual(gate(p,work)["eligible_refresh_anchor_cap"],32)
        p["before"]["greedy"]["a128=>a8"]["first_round_accepted_difference"]["ci95"][0]=-.11
        self.assertEqual(gate(p,work)["eligible_refresh_anchor_cap"],32)
        p["terminal"]["stochastic"]["initial=>a32"]["first_round_accepted_difference"]["ci95"][0]=0
        self.assertEqual(gate(p,work)["eligible_refresh_anchor_cap"],128)
        p["after"]["stochastic"]["a8=>a128"]["committed_throughput_relative_difference"]["ci95"][0]=-.051
        self.assertEqual(gate(p,work)["cap_decision"],"hold")

    def test_pooled_gain_cannot_hide_a_single_law_regression(self):
        p=self.panel()
        work={f"a{c}":{"warmup":{"totals":{"supervised_prediction_rows":c,"teacher_token_rows":55}}} for c in CAPS}
        for axis in PANELS:
            for target in CAPS:
                ref=32 if target==8 else 8
                comparison=f"a{ref}=>a{target}"
                p[axis]["greedy"][comparison]["first_round_accepted_difference"]["ci95"]=[.25,.35]
                p[axis]["stochastic"][comparison]["first_round_accepted_difference"]["ci95"]=[-.2,-.12]
                p[axis]["pooled_diagnostic"][comparison]["first_round_accepted_difference"]["ci95"]=[.01,.09]
        self.assertEqual(gate(p,work)["cap_decision"],"hold")

    def test_all_six_laws_wait_for_training_and_decision_requires_exact_set(self):
        units=specs(Path("/training"),"a"*40,"b"*40)
        self.assertEqual(len(units),8)
        self.assertEqual(len(units[0]["requires_units"]),3)
        self.assertEqual(units[-1]["requires_units"],[u["id"] for u in units[1:-1]])
        for u in units[1:-1]:
            self.assertEqual(u["requires_units"],[units[0]["id"]])
            self.assertEqual(u["child_argvs"][0][3],"measure")
            self.assertEqual(u["argv"][4:],u["child_argvs"][0][4:])

    def test_cross_cap_reader_accepts_only_registered_row_match_and_recipes(self):
        import json
        import test_study_selection as support
        from training.candidate_retention import sha_file, write_json
        from training.select_reserve_checkpoint import checked_panel
        fixture=support.StudySelectionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        candidates=fixture.make_candidates()
        panel=fixture.panel(candidates,"greedy")
        run=json.loads((panel/"run.json").read_bytes())
        target={"milestone":5,"side":"after"}
        run["row_match"]=target
        write_json(panel/"run.json",run)
        summary=json.loads((panel/"summary.json").read_bytes())
        summary["run_sha256"]=sha_file(panel/"run.json")
        summary["curricula"][list(candidates)[1]]["refresh_anchors"]=128
        write_json(panel/"summary.json",summary)
        args=([panel],fixture.sig,candidates,fixture.val,("greedy",))
        data,_=checked_panel(*args,row_match=target,curricula=summary["curricula"])
        self.assertEqual(set(data),{"greedy"})
        with self.assertRaises(ValueError):
            checked_panel(*args,row_match={"milestone":5,"side":"before"},curricula=summary["curricula"])
        with self.assertRaises(ValueError):
            checked_panel(*args,row_match=target)
