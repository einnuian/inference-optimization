import hashlib
import json
import os
import subprocess
import sys
from unittest.mock import patch
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from training.profile_training_window import repeat_ids
from training.qualify_h100 import check_state, check_step, lease_fds, pick_rows, recovered_step, trainer_args


class QualificationTest(unittest.TestCase):
    def test_reduced_anchors_and_native_anchors_have_distinct_arguments(self):
        args = SimpleNamespace(root=Path("/run"),method="dspark")
        short = trainer_args(args,1,False,Path("/rows"),Path("/output"))
        full = trainer_args(args,1,True,Path("/rows"),Path("/output_native"))
        self.assertEqual(short[short.index("--smoke-anchors")+1], "4")
        self.assertNotIn("--smoke-anchors", full)
        self.assertEqual(full[full.index("--global-batch")+1],"1")

    def test_b_recovers_after_signal_before_first_optimizer_commit(self):
        args = SimpleNamespace(root=Path("/run"),method="b")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.assertNotIn("--resume", trainer_args(args,1,False,Path("/rows"),run))
            (run/"run-signature.json").write_text("{}")
            self.assertIn("--resume", trainer_args(args,1,False,Path("/rows"),run))

    def test_restore_or_reject_evidence(self):
        ready = {"event":"ready","restored_steps":1}
        step = {"step":2,"native_loss":2.5,"grad_norm":1.}
        event = check_step([ready,step],"eagle3",2)
        self.assertEqual(event["start_step"],1)
        for bad in [{"grad_norm":0.},{"grad_norm":float("nan")},{"native_loss":float("inf")}]:
            with self.assertRaises(ValueError):
                check_step([ready, {**step, **bad}],"eagle3",2)
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            old=d/"restart-eagle3-12.log"
            old.write_text("\n".join(map(json.dumps,(ready,step))))
            (d/"restart-eagle3-13.log").write_text('{"event":"interrupted"}\n')
            recovered,path=recovered_step(d,"restart-eagle3","eagle3",2)
            self.assertEqual(path,old)
            self.assertEqual(recovered,event)

    def test_durable_adam_master_state_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            model = torch.nn.Linear(2,1,bias=False)
            opt=torch.optim.AdamW(model.parameters(),lr=.01)
            signature={"format":1}
            (d/"run.json").write_text(json.dumps(signature))
            def save(step):
                torch.save(dict(signature=signature,steps=step,optimizer={
                    "fp32_params":[model.weight.detach()],
                    "optimizer_state_dict":opt.state_dict()}),d/"latest.pt")
                return check_state(d/"latest.pt","dspark")
            self.assertEqual(save(0)["maximum_adam_step"],0)
            results=[]
            for step in (1,2):
                opt.zero_grad()
                model(torch.ones(1,2)).sum().backward()
                opt.step()
                results.append(save(step))
            self.assertNotEqual(results[0]["sampled_weight_sha256"],results[1]["sampled_weight_sha256"])
            self.assertEqual(results[1]["checkpoint_step"],2)
            (d/"run.json").write_text('{"format":2}')
            with self.assertRaisesRegex(ValueError,"signature"):
                check_state(d/"latest.pt","dspark")

    def test_turn_selection_preserves_generated_ids_and_filters_long_or_duplicate_conversations(self):
        rev = "a"*40
        def line(i,conv,answer):
            return json.dumps(dict(id=str(i),conversation_id=conv,group_id=conv,source="fixture",split="train",
                                   target_revision=rev,tokenizer_revision=rev,prompt_ids=[3,4],completion_ids=[i]*answer,
                                   assistant_loss_mask=[0,0]+[1]*answer))+"\n"
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            lines=[line(5,"a",1),line(6,"a",20),line(7,"a",20),line(8,"b",150),line(9,"c",20)]
            data="".join(lines).encode()
            (d/"turns.jsonl").write_bytes(data)
            (d/"manifest.json").write_text(json.dumps(dict(identity={"revision":rev,"split":"train"},
                    files={"turns.jsonl":hashlib.sha256(data).hexdigest()})))
            result=pick_rows(d,rev,d/"real.jsonl",64)
            self.assertEqual([r["id"] for r in result["real_turns"]],["6","9"])
            self.assertEqual((d/"real.jsonl").read_text(),lines[1]+lines[4])
            (d/"turns.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError,"hash"):
                pick_rows(d,rev,d/"real.jsonl",64)

    def test_worker_lease_survives_wrapped_python_exec(self):
        with tempfile.TemporaryFile() as f, patch.dict(os.environ, HPML_WORK_LEASE_FD=str(f.fileno())):
            child = subprocess.check_output([sys.executable,"-c",
                "import os; print(os.fstat(int(os.environ['HPML_WORK_LEASE_FD'])).st_ino)"],
                pass_fds=lease_fds(), text=True)
            self.assertEqual(int(child), os.fstat(f.fileno()).st_ino)
        with patch.dict(os.environ, HPML_WORK_LEASE_FD="2"), self.assertRaises(ValueError):
            lease_fds()

    def test_window_has_exact_sequence_extent(self):
        self.assertEqual(repeat_ids([2,5],5),[2,5,2,5,2])
        self.assertEqual(len(repeat_ids([2,5],4096))+len(repeat_ids([7],4096)),8192)
        self.assertEqual(len(repeat_ids([2,5],8192-7))+7,8192)
