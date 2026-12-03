import json
from pathlib import Path
import tempfile
import unittest

from training.candidate_retention import sha_file, write_json
from training.cluster.run_selection_law import one_attempt


class LawRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output=Path(directory.name)/"selection-greedy"
        self.identity={"checkpoint_sha256":{"step-2":"a"},"selection_sha256":"b","runtime":"x","law":"greedy"}
        self.state={"signal":None}
        self.count=0

    def finish(self,job):
        self.count+=1
        write_json(self.output/"summary.json",{"job":job,"gpu":"device-"+job})
        return 0

    def verify(self,job):
        path=self.output/"summary.json"
        record=json.loads(path.read_bytes())
        if record["job"]!=job:
            raise ValueError("Wrong physical allocation")
        return {**record,"summary_sha256":sha_file(path)}

    def run_case(self,job,task):
        return one_attempt(self.output,self.identity,job,task,self.verify,self.state)

    def test_restart_archives_partial_and_preserves_completed_other_law(self):
        other=self.output.parent/"selection-stochastic"
        other.mkdir()
        (other/"completed-law.json").write_text("unrelated law")
        def partial():
            (self.output/"cycles.jsonl").write_text("original partial rows")
            return 75
        self.assertEqual(self.run_case("1",partial),75)
        self.assertEqual(self.run_case("2",lambda:self.finish("2")),0)
        archive=next((self.output.parent/"selection-attempts").iterdir())
        self.assertEqual((archive/"cycles.jsonl").read_text(),"original partial rows")
        self.assertEqual((other/"completed-law.json").read_text(),"unrelated law")
        self.assertEqual(self.run_case("3",lambda:self.fail("Complete law must be reused")),0)
        self.assertEqual(self.count,1)
        self.assertEqual(json.loads((self.output/"completed-law.json").read_text())["evidence"]["gpu"],"device-2")

    def test_crash_after_finished_child_recovers_checked_receipt_without_gpu_work(self):
        def crash():
            self.finish("1")
            return 75
        self.assertEqual(self.run_case("1",crash),75)
        self.assertEqual(self.run_case("2",lambda:self.fail("The prior child completed its raw panel")),0)
        ready=self.output/"completed-law.json"
        before=ready.read_bytes()
        self.identity={**self.identity,"runtime":"other build"}
        with self.assertRaisesRegex(ValueError,"existing completed"):
            self.run_case("3",lambda:self.fail("Changed inputs must preserve existing evidence"))
        self.assertEqual(ready.read_bytes(),before)

    def test_modified_completed_raw_file_fails_closed(self):
        self.assertEqual(self.run_case("1",lambda:self.finish("1")),0)
        write_json(self.output/"summary.json",{"job":"1","gpu":"different"})
        with self.assertRaisesRegex(ValueError,"existing completed"):
            self.run_case("2",lambda:self.fail("Completed evidence changed"))
