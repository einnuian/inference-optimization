import copy
import json
from pathlib import Path
import tempfile
import unittest

from training.released_development import METHODS, read_panel
from training.released_accounting import account, eager_decisions, schedule
from training.summarize_released_development import load_cell


class DevelopmentTests(unittest.TestCase):
    def test_manifest_and_rotation(self):
        rows=read_panel()
        self.assertEqual(len({r["source"] for r in rows}),11)
        plan=schedule(list(METHODS))
        self.assertEqual(len(set(plan)),30)
        starts=[next(m for r,m,a in plan if r==i) for i in range(3)]
        self.assertEqual(len(set(starts)),3)

    def test_greedy_full_partial_all_rejected(self):
        pre={"submitted":None,"accepted_before_stop":0,"tokens":[8]}
        full=eager_decisions([8,1,2,3],[1,2,3,4])
        partial=eager_decisions([4,2,6,5],[2,3,5,6])
        miss=eager_decisions([3,7,8],[0,1,2])
        counts=account([pre,full,partial,miss],[8,1,2,3,4,2,3,0],{0},12)["totals"]
        self.assertEqual(counts,dict(verification_rounds=3,submitted=8,accepted_before_stop=4,accepted_emitted=4,
                                    bonus_emitted=1,correction_emitted=2,target_only_tokens=1,emitted=8))

    def test_eos_and_output_cap_clip_accepted_and_bonus(self):
        e=[{"submitted":None,"accepted_before_stop":0,"tokens":[8]},
           eager_decisions([8,1,2,3],[1,2,3,4])]
        for completion,stop,cap in [([8,1,2],{2},8),([8,1,2],{99},3)]:
            t=account(e,completion,stop,cap)["totals"]
            self.assertEqual((t["submitted"],t["accepted_before_stop"],t["accepted_emitted"],t["bonus_emitted"]),(3,3,2,0))
        # A native author can execute a terminal round after hitting the cap.
        t=account(e+[eager_decisions([4,2],[2,3])],[8,1,2],set(),3)["totals"]
        self.assertEqual((t["verification_rounds"],t["submitted"],t["emitted"]),(2,4,3))

    def test_prefill_eos_and_target_only_steps(self):
        pre={"submitted":None,"accepted_before_stop":0,"tokens":[8]}
        t=account([pre],[8],{8},32)["totals"]
        self.assertEqual((t["verification_rounds"],t["target_only_tokens"]),(0,1))
        count=account([pre,eager_decisions([8],[9])],[8,9],{9},32)["totals"]
        self.assertEqual((count["verification_rounds"],count["target_only_tokens"],count["bonus_emitted"]),(1,2,0))

    def test_invalid_native_trace_fails(self):
        e=[{"submitted":1,"accepted_before_stop":1,"tokens":[9,7]}]
        for completion in ([8,7],[9],[9,7,8]):
            with self.subTest(completion=completion), self.assertRaises(ValueError):
                account(e,completion,{7},8)


class PublicationTests(unittest.TestCase):
    def test_complete_matrix_checks_evidence_and_speed(self):
        from training import summarize_released_development as reporter
        from training.released_development import CAP,PANEL_SHA,sha
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            panel=read_panel()
            for method in METHODS:
                stages=[("audit",0,"draft")] + [("timed",r,arm) for r in range(3) for arm in ("ar","draft")]
                for stage,r,arm in stages:
                    folder=root/f"{stage}-{r}-{method}-{arm}"
                    folder.mkdir()
                    ident=dict(target="target",model=method,method=method,arm=arm,stage=stage,repeat=r,
                               panel_sha256=PANEL_SHA,cap=CAP,eos=[2],gate_sha256="gate",source_sha256={},
                               versions={},backend="fixture",gpu="H100",node="node",gpu_uuid="uuid")
                    rows=[]
                    for p in panel:
                        row={"id":p["id"],"source":p["source"],"prompt_ids":[5],"completion_ids":[2]}
                        if stage=="audit":
                            row["accounting"]=account([{"submitted":None,"accepted_before_stop":0,"tokens":[2]}],[2],{2},CAP)
                        else:
                            row["request_seconds"]=2. if arm=="ar" else 1.
                        rows.append(row)
                    row_path=folder/"rows.jsonl"
                    row_path.write_text("".join(json.dumps(x)+"\n" for x in rows))
                    (folder/"cell.json").write_text(json.dumps({"identity":ident,"rows_sha256":sha(row_path),"count":32}))
            results=reporter.summary(root)
            self.assertEqual(results["methods"]["dspark"]["by_source"]["all"]["speedup_over_own_ar"],2.)
            self.assertEqual(results["methods"]["dspark"]["by_source"]["all"]["distinct_prompts"],32)
            self.assertEqual(results["methods"]["dspark"]["by_source"]["all"]["timed_request_repetitions"],96)
            file=root/"timed-2-dspark-ar"/"rows.jsonl"
            file.write_text(file.read_text().replace('"completion_ids": [2]','"completion_ids": [3]'))
            with self.assertRaisesRegex(ValueError,"changed rows"):
                reporter.summary(root)
            path=file.parent/"cell.json"
            receipt=json.loads(path.read_text())
            receipt["rows_sha256"]=sha(file)
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,"Greedy token mismatch"):
                reporter.summary(root)
