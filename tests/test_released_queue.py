import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import unittest

from training.cluster.run_released_queue import digest, rendezvous, run_child, sequence, stages, validate
from training.qualify_released import PROMPTS


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.ident={"method":"dspark","target_revision":"t","draft_revision":"d","catalog_sha256":"c",
                    "qualifier_sha256":"q","versions":{},"cap":32,"prompts":list(PROMPTS),"temperature":0.}
        self.stop={"signal":None}
        self.calls=[]
        self.commands=stages("dspark",self.folder,self.folder,sys.executable)

    def execute(self, argv):
        stage=argv[3]
        self.calls.append(stage)
        if stage=="compare":
            data={"status":"passed","identity":self.ident,
                  "rows_sha256":[digest(self.folder/(s+".json")) for s in ("ar","draft")]}
            name="comparison"
        else:
            data={"stage":stage,"identity":self.ident,
                  "outputs":[{"prompt":p,"prompt_ids":[1],"completion_ids":[2]} for p in PROMPTS],
                  "evidence":{"seven_observed":stage=="draft"}}
            name=stage
        (self.folder/(name+".json")).write_text(json.dumps(data))
        return 0

    def test_interrupted_after_ar_resumes_draft_and_compare(self):
        def interrupted(argv):
            if argv[3]=="draft":
                return 75
            return self.execute(argv)
        self.assertEqual(sequence(self.commands,self.folder,self.ident,interrupted,self.stop),75)
        self.assertEqual(self.calls,["ar"])
        self.assertEqual(sequence(self.commands,self.folder,self.ident,self.execute,self.stop),0)
        self.assertEqual(self.calls,["ar","draft","compare"])
        self.assertEqual(sequence(self.commands,self.folder,self.ident,self.execute,self.stop),0)
        self.assertEqual(len(self.calls),3)

    def test_prior_corruption_and_changed_source_fail(self):
        sequence(self.commands,self.folder,self.ident,self.execute,self.stop)
        ar=self.folder/"ar.json"
        original=ar.read_text()
        ar.write_text(original+"\n")
        with self.assertRaisesRegex(ValueError,"artifact changed"):
            sequence(self.commands,self.folder,self.ident,self.execute,self.stop)
        ar.write_text(original)
        with self.assertRaisesRegex(ValueError,"input, code or runtime"):
            sequence(self.commands,self.folder,{**self.ident,"qualifier_sha256":"z"},self.execute,self.stop)

    def test_failure_never_launches_following_stage(self):
        called=[]
        def fail(argv):
            called.append(argv[3])
            return 9
        self.assertEqual(sequence(self.commands,self.folder,self.ident,fail,self.stop),9)
        self.assertEqual(called,["ar"])

    def test_child_receives_real_shared_lease(self):
        lock=self.folder/"lease"
        with lock.open("w") as held:
            fcntl.flock(held,fcntl.LOCK_EX)
            script=("import os,sys,fcntl; fcntl.flock(int(sys.argv[1]),fcntl.LOCK_EX|fcntl.LOCK_NB);"
                    " assert os.getpgid(0)==os.getpid()")
            self.assertEqual(run_child([sys.executable,"-c",script,str(held.fileno())],dict(os.environ),
                                       [held.fileno()],{"signal":None,"child":None}),0)

    def test_interrupted_child_ends_process_group(self):
        from training.cluster.run_released_queue import terminate
        state={"signal":None,"child":None}
        def interrupt(signum,frame):
            state["signal"]=signum
            terminate(state["child"])
        old=signal.signal(signal.SIGUSR1,interrupt)
        try:
            code=run_child([sys.executable,"-c","import os,time,signal; os.kill(os.getppid(),signal.SIGUSR1); time.sleep(12)"],
                           dict(os.environ),[],state)
            self.assertEqual(code,75)
        finally:
            signal.signal(signal.SIGUSR1,old)

    def test_rendezvous_respects_listeners_and_surviving_children(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0))
            busy=listener.getsockname()[1]
            with socket.socket() as tmp:
                tmp.bind(("127.0.0.1",0))
                free=tmp.getsockname()[1]
            with rendezvous(self.folder,{},[busy,free]) as env:
                self.assertEqual(int(env["MASTER_PORT"]),free)
                fd=int(env["HPML_MASTER_PORT_FD"])
                child=subprocess.Popen([sys.executable,"-c","import sys; sys.stdin.read()"],
                                       stdin=subprocess.PIPE,pass_fds=(fd,))
                self.addCleanup(child.kill)
            try:
                with self.assertRaisesRegex(RuntimeError,"no available"):
                    with rendezvous(self.folder,{},[busy,free]):
                        self.fail("A second evaluator acquired the first evaluator's TCP slot")
            finally:
                child.communicate(timeout=3)
            with rendezvous(self.folder,{},[busy,free]) as env:
                self.assertEqual(int(env["MASTER_PORT"]),free)
