"""Render inactive complete-response units for a finished Experiment 2 pilot or qualification."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys


TARGET = "b968826d9c46dd6066d109eabc6255188de91218"
SHARED_SOURCES = tuple("training/" + name for name in ("reserve_b.py", "reserve_rollout.py", "reserve_teacher.py"))


def predecessor(root, doc):
    commit = doc["source_commit"]
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("The producer descriptor needs its immutable source commit")
    tag = commit[:8]
    argv = doc["argv"]
    python = str(root.parent / "envs/team-peagle-cu124-py310/bin/python")
    if doc["id"] == f"training-restart-b-{tag}":
        arm = "qualification"
        command = ["qualify", "--root", str(root), "--arm", "b", "--stage", "restart"]
        receipt = "qualification/training-v2/restart-b.passed.json"
        checkpoint = "qualification/training-v2/short-b/checkpoint.pt"
        fields = {"status": "passed", "identity.stage": "restart", "identity.method": "b",
                  "identity.teacher_revision": TARGET, "result.state.checkpoint_step": 2}
    else:
        matched = re.fullmatch(r"training-pilot-(b-a(?:8|32|128))-" + tag, doc["id"])
        if not matched:
            raise ValueError("Expected a one-pass Experiment 2 pilot or the B restart qualification")
        arm = matched.group(1)
        command = ["pilot", "--root", str(root), "--arm", arm]
        receipt = f"study-v1/10k/{arm}-s42/training-complete.json"
        checkpoint = f"study-v1/10k/{arm}-s42/checkpoint.pt"
        fields = {"status": "passed", "arm": arm, "teacher_revision": TARGET}
    if (argv != [python, "-m", "training.cluster.unattended_training", *command]
            or doc["lane"] != "gpu" or doc["cwd"] != str(root / "source-releases" / commit)):
        raise ValueError("The producer command, resource lane or source path differs from registration")
    registered = [r.get("fields", {}) for r in doc["produces"] if r["path"] == receipt]
    if len(registered) != 1 or any(registered[0].get(k) != v for k, v in fields.items()):
        raise ValueError("The producer does not publish the registered pass receipt")
    if arm != "qualification":
        fields["source_commit"] = commit
    return arm, python, receipt, fields, checkpoint


def render(checkout, root, revision, descriptors, destination):
    from tools.build_data_units import approved_ref
    from tools.build_released_units import source_hashes, worker_module

    if (not root.is_absolute() or not re.fullmatch("[a-f0-9]{40}", revision)
            or destination.resolve().is_relative_to((root / "queue").resolve()) or destination.name == "queue"):
        raise ValueError("Use an exact benchmark revision, absolute training root and inactive output directory")
    kind = subprocess.check_output(["git", "-C", str(checkout), "cat-file", "-t", revision], text=True).strip()
    if kind != "commit":
        raise ValueError("The benchmark release must identify a Git commit")
    worker = worker_module(checkout)
    results = []
    seen = set()
    for doc in descriptors:
        arm, python, receipt, fields, checkpoint = predecessor(root, doc)
        if arm in seen:
            raise ValueError(f"Duplicate producer for {arm}")
        seen.add(arm)
        qual = arm == "qualification"
        release = root / "source-releases" / revision
        greedy = None
        for law in (["both"] if qual else ["greedy", "stochastic"]):
            argv = [python, "-m", "training.cluster.run_reserve_responses", "--root", str(root), "--arm", arm,
                    "--law", law, "--producer-commit", doc["source_commit"]]
            assets = ["training/released_dev32.json"]
            if qual:
                assets.append("training/reserve_response_smoke2.json")
            hashes = source_hashes(checkout, revision, [argv], assets, worker)
            if any(doc["source_hashes"].get(path) != hashes[path] for path in SHARED_SOURCES):
                raise ValueError("The benchmark and producer disagree on the drafter, verifier or target adapter")
            unit_id = f"response-{arm}-{law}-{revision[:8]}"
            folder = f"measurements/reserve-responses/{revision}/{arm}/{law}/"
            evidence = {"status": "passed", "identity.arm": arm, "identity.law": law,
                        "identity.source_commit": revision, "identity.producer_commit": doc["source_commit"],
                        "identity.target_revision": TARGET}
            result = dict(id=unit_id, lane="gpu", priority=18 if qual else 29,
                argv=argv, resume_argv=argv, child_argvs=[], cwd=str(release), source_commit=revision,
                source_hashes=hashes, requires_units=[approved_ref(doc)], requires_files=[
                    {"path": receipt, "fields": fields}, {"path": checkpoint},
                    {"path": "teacher-snapshot.json", "fields": {"model_id": "Qwen/Qwen3-8B", "revision": TARGET}},
                    {"path": "teacher-acquisition.json", "fields": {"status": "passed", "revision": TARGET}}],
                produces=[{"path": folder+"complete.json", "fields": evidence},
                          *({"path": folder+file} for file in ("run.json", "responses.jsonl", "summary.json", "conditional-drift.json"))],
                min_free_bytes=1024**3, min_remaining_seconds=900 if qual else 7200,
                reviewer=None, review_status="candidate")
            if law == "stochastic":
                result["requires_units"].append(approved_ref(greedy))
            elif law == "greedy":
                greedy = result
            worker.verify({**result, "cwd": str(checkout), "reviewer": "gpt-6.2-astra", "review_status": "passed"})
            results.append(result)
    destination.mkdir(parents=True, exist_ok=True)
    for result in results:
        path = destination / (result["id"] + ".candidate.json")
        content = json.dumps(result, indent=2) + "\n"
        if path.exists():
            if path.read_text() != content:
                raise ValueError(f"Existing response descriptor differs: {path}")
        else:
            with path.open("x") as stream:
                stream.write(content)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "training-root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--producer-descriptor", required=True, type=Path, action="append")
    opts = parser.parse_args()
    checkout = opts.checkout.resolve()
    sys.path.insert(0, str(checkout))
    render(checkout, opts.training_root, opts.revision,
           [json.loads(path.read_text()) for path in opts.producer_descriptor], opts.output)


if __name__ == "__main__":
    main()
