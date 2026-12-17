"""Build inactive source-bound CPU and GPU work units for the nested data stages."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from .build_released_units import source_hashes
else:
    from build_released_units import source_hashes


def approved_ref(unit):
    final = {**unit, "review_status": "passed", "reviewer": "gpt-6.2-astra"}
    canonical = json.dumps(final, sort_keys=True, separators=(",", ":")).encode()
    return {"id": unit["id"], "request_sha256": hashlib.sha256(canonical).hexdigest()}


def graph(root, revision, initial, pilot_width=256, study_width=512, full_width=512):
    from training import data_stages as data

    if (
        initial["id"] != "010-generate-qualification-v2"
        or initial["review_status"] != "passed"
        or initial["reviewer"] != "gpt-6.2-astra"
    ):
        raise ValueError("Pass the original reviewed eight-conversation generation descriptor")
    stem = revision[:8]
    spec = str(root.parent / "envs/hspec-cu129-py313/bin/python")
    base = str(root / "envs/baselines-torch291-cu126/bin/python")
    usr = [spec, "-m", "training.data_stages"]
    gate = "qualification/training-v2"
    qual = root / gate
    grouped = root / "data/grouped-final"
    common = [
        {"path": "data/grouped-final/manifest.json", "sha256": data.CORPUS_SHA},
        {"path": "data/grouped-final-audit-14237855.json", "sha256": data.AUDIT_SHA},
        {"path": "teacher-acquisition.json", "fields": {"status": "passed", "revision": data.TEACHER}},
    ]

    def spec_for(name, lane, cmd, depends, produces, priority, *, requires=(), gib=1):
        return dict(
            id=name,
            lane=lane,
            priority=priority,
            argv=list(map(str, cmd)),
            requires_units=depends,
            requires_files=list(requires),
            produces=produces,
            min_free_bytes=gib * 1024**3,
        )

    def receipt(relative, **fields):
        return {"path": str(relative), "fields": fields}

    def name(suffix):
        return "data-" + suffix + "-" + stem

    # The external 010 descriptor predates worker output fingerprints. Check its pass record and
    # independently rehash both immutable generation exports before selecting or reusing them.
    first = spec_for(
        name("qualification-audit"),
        "cpu",
        [
            spec,
            "-m",
            "training.audit_generation",
            "--snapshot",
            root / "teacher-snapshot.json",
            "--generation",
            qual / "generation",
        ],
        ["@initial"],
        [
            receipt(
                gate + "/generation-generation-audit.json", status="passed", target_revision=data.TEACHER
            )
        ],
        10,
        requires=[
            *common,
            receipt(
                gate + "/generate.passed.json",
                status="passed",
                **{"identity.conversation_limit": 8, "identity.teacher_revision": data.TEACHER},
            ),
            receipt(
                gate + "/generation/manifest.json",
                conversations=8,
                **{
                    "identity.stop_index": 8,
                    "identity.start_index": 0,
                    "identity.split": "train",
                    "identity.corpus_manifest_sha256": data.CORPUS_SHA,
                },
            ),
        ],
    )
    yield first
    yield spec_for(
        name("qualification-select"),
        "cpu",
        [base, "-m", "training.qualify_h100", "select-rows", "--root", root, "--qualification-dir", qual],
        [first["id"]],
        [
            receipt(
                gate + "/select-rows.passed.json",
                status="passed",
                **{"identity.stage": "select-rows", "identity.teacher_revision": data.TEACHER},
            ),
            {"path": gate + "/real-turns.jsonl"},
        ],
        10,
    )
    runtime = spec_for(
        name("screen-runtime"),
        "cpu",
        [*usr, "runtime", "--root", root],
        [],
        [receipt("data/generation-v1/screen-runtime.json", status="passed")],
        10,
    )
    yield runtime
    previous = first["id"]
    for rung, width, priority in (
        ("10k", pilot_width, 20),
        ("100k", study_width, 70),
        ("full", full_width, 80),
    ):
        uids = []
        stage = {"10k": "pilot", "100k": "development", "full": "final"}[rung]
        for split, lo, hi, path in data.new_chunks(root, rung, width):
            key = "train-" + rung if split == "train" else split.replace("_", "-")
            cmd = [
                spec,
                "-m",
                "training.regenerate_turns",
                "--snapshot",
                root / "teacher-snapshot.json",
                "--input",
                grouped / (key + ".jsonl"),
                "--manifest",
                grouped / "manifest.json",
                "--output",
                path,
                "--state",
                path.with_suffix(".sqlite"),
                "--stage",
                stage,
                "--split",
                split,
                "--start-index",
                lo,
                "--stop-index",
                hi,
                "--batch-size",
                16,
            ]
            result = receipt(
                path.relative_to(root) / "manifest.json",
                conversations=hi - lo,
                **{
                    "identity.split": split,
                    "identity.start_index": lo,
                    "identity.stop_index": hi,
                    "identity.corpus_manifest_sha256": data.CORPUS_SHA,
                    "identity.revision": data.TEACHER,
                },
            )
            # Numeric interval before split interleaves selection with training on a lexical tie.
            unit = spec_for(
                name(f"{rung}-gen-{lo:07d}-{split}"),
                "gpu",
                cmd,
                [previous],
                [result],
                priority,
                requires=common,
                gib=2,
            )
            yield unit
            uids.append(unit["id"])
        audit = spec_for(
            name(rung + "-audit"),
            "cpu",
            [*usr, "audit", "--root", root, "--rung", rung, "--chunk-size", width],
            uids + [previous],
            [
                receipt(
                    "data/generation-v1/" + rung + "-audit.json",
                    status="passed",
                    rung=rung,
                    target_revision=data.TEACHER,
                )
            ],
            priority,
        )
        yield audit
        screen = spec_for(
            name(rung + "-screen"),
            "cpu",
            [*usr, "screen", "--root", root, "--rung", rung, "--chunk-size", width],
            [audit["id"], runtime["id"], previous],
            [
                receipt(
                    "data/screened-v1/" + rung + "/manifest.json",
                    rung=rung,
                    coverage_status="registered-native-protocol",
                    **{
                        "core.target_revision": data.TEACHER,
                        "core.corpus_manifest_sha256": data.CORPUS_SHA,
                    },
                ),
                receipt(
                    "data/screened-v1/" + rung + "-training-inputs.json",
                    status="passed",
                    rung=rung,
                    target_revision=data.TEACHER,
                ),
            ],
            priority,
            gib={"10k": 3, "100k": 8, "full": 32}[rung],
        )
        yield screen
        previous = screen["id"]


def render(checkout, root, revision, initial, output, widths):
    sys.path.insert(0, str(checkout))
    from training.cluster import job_worker

    @lru_cache
    def hashes(module):
        return source_hashes(checkout, revision, [["python", "-m", module]], [], job_worker)

    refs = {"@initial": approved_ref(initial)}
    for spec in graph(root, revision, initial, *widths):
        dependencies = [refs[uid] for uid in spec["requires_units"]]
        command = spec["argv"]
        unit = dict(
            **{**spec, "requires_units": dependencies},
            source_commit=revision,
            cwd=str(root / "source-releases" / revision),
            source_hashes=hashes(command[2]),
            resume_argv=command,
            reviewer=None,
            review_status="candidate",
        )
        refs[unit["id"]] = approved_ref(unit)
        path = output / (unit["id"] + ".candidate.json")
        encoded = json.dumps(unit, indent=2) + "\n"
        if path.exists() and path.read_text() != encoded:
            raise ValueError(f"Candidate identity changed: {path}")
        path.write_text(encoded)
    return refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--training-root", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--generation-descriptor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for name, default in (("pilot", 256), ("study", 512), ("full", 512)):
        p.add_argument("--" + name + "-chunk-size", type=int, default=default)
    args = p.parse_args()
    widths = (args.pilot_chunk_size, args.study_chunk_size, args.full_chunk_size)
    if (
        min(widths) < 1
        or not re.fullmatch("[0-9a-f]{40}", args.revision)
        or not args.training_root.is_absolute()
    ):
        p.error("Expected positive chunk sizes, a full release SHA and an absolute cluster root")
    output = args.output.resolve()
    if output.name == "queue":
        p.error("Render into an inactive candidate directory")
    output.mkdir(parents=True, exist_ok=True)
    refs = render(
        args.checkout.resolve(),
        args.training_root,
        args.revision,
        json.loads(args.generation_descriptor.read_bytes()),
        output,
        widths,
    )
    print(
        json.dumps(
            {
                "candidate_units": len(refs) - 1,
                "terminal_units": {
                    key: value
                    for key, value in refs.items()
                    if "-screen-" in key or "qualification-select" in key
                },
            }
        )
    )


if __name__ == "__main__":
    main()
