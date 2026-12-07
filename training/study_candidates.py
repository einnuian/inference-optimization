"""Register the actual supervised-row counts and durable weights surrounding each frozen milestone."""
import hashlib
import json
from pathlib import Path

from .candidate_retention import sha_file, sync_dir, write_json


def required_selection_steps(signature):
    """Return the joint checkpoints required by this study's local training schedule."""
    warmup = signature["warmup_steps"]
    final = warmup + signature["joint_steps"]
    steps = {step for step in signature.get("checkpoint_step", ()) if step > warmup}
    if final > warmup:
        steps.add(final)
        if signature.get("curriculum", "legacy") == "legacy" and "continuation" not in signature:
            steps.add(warmup + 1)
    return steps


class StudyCandidates:
    def __init__(self, run, signature, saved=None):
        self.run = Path(run)
        self.folder = self.run / "study-candidates"
        self.folder.mkdir(exist_ok=True)
        self.signature = signature
        encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        self.signature_sha = hashlib.sha256(encoded).hexdigest()
        self.milestones = signature["row_milestone"]
        if self.milestones != sorted(set(self.milestones)) or any(type(x) != int or x <= 0 for x in self.milestones):
            raise ValueError("Supervised-row milestones must be unique, increasing positive integers")
        self.data = saved if saved is not None else {
            "signature_sha256": self.signature_sha, "milestones": self.milestones, "supervised_rows": 0,
            "candidates": {}, "brackets": {}}
        if self.data["signature_sha256"] != self.signature_sha or self.data["milestones"] != self.milestones:
            raise ValueError("The study checkpoint uses another training signature or row milestone list")
        if saved is not None:
            for candidate in self.data["candidates"].values():
                path = self.run / candidate["path"]
                if not path.is_file() or sha_file(path) != candidate["sha256"]:
                    raise ValueError("A study candidate differs from the durable optimizer checkpoint")

    def crossing(self, batch_rows):
        before = self.data["supervised_rows"]
        return [v for v in self.milestones if before < v <= before + batch_rows]

    def capture(self, step, rows, model, save_weights):
        key = str(step)
        prior = self.data["candidates"].get(key)
        if prior is not None:
            if prior["supervised_rows"] != rows:
                raise ValueError("The same candidate step has incompatible cumulative row counts")
            return prior
        path = self.folder / f"step-{step}.pt"
        save_weights(path, {"step": step, "supervised_rows": rows, "config": self.signature["config"],
                            "signature": self.signature, "model": model.state_dict()})
        sync_dir(self.folder)
        record = {"step": step, "supervised_rows": rows, "path": str(path.relative_to(self.run)),
                  "sha256": sha_file(path)}
        self.data["candidates"][key] = record
        return record

    def advance(self, step, batch_rows, crossed):
        if self.crossing(batch_rows) != crossed:
            raise ValueError("Row milestones differ from actual supervision in this update")
        before = self.data["supervised_rows"]
        after = before + batch_rows
        if crossed:
            for i,n in ((step,before), (step + 1,after)):
                if self.data["candidates"][str(i)]["supervised_rows"] != n:
                    raise ValueError("Milestone bracket weights must cover the registered row totals")
        for threshold in crossed:
            self.data["brackets"][str(threshold)] = {"before_step":step, "after_step":step + 1,
                                                     "before_rows":before, "after_rows":after}
        self.data["supervised_rows"] = after

    def publish(self, completed_steps, total_steps):
        # The trainer first replaces the durable optimizer checkpoint containing this exact registry.
        write_json(self.run / "study-candidates.json", {**self.data, "completed_steps": completed_steps,
                   "unreached_milestones":[v for v in self.milestones if str(v) not in self.data["brackets"]],
                   "total_steps": total_steps, "study_complete": completed_steps == total_steps})
