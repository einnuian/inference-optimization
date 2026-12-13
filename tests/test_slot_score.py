"""Exercise the four-slot experiment from process receipts to paired results."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from test_slot_graph import passing
from test_slot_benchmark import data as examples
from training.candidate_retention import write_json
from training.reuse.artifacts import digest, read
from training.reuse.native_engine import sgl_options
from training.reuse.native_panel import PLUGIN, finish, schedule
from training.reuse.pilot import append
from training.reuse.slot_decode import POLICIES, allocation, evidence
from training.reuse.slot_parity import GEOMETRY, LENGTHS
from training.reuse.stream_benchmark import record, sequence, warm_queue
from training.reuse.stream_score import collect, summarize, validate_timing


def parity():
    return [dict(mode=m, owner=i, prefix=LENGTHS[i], width=w, identical_cache=True,
                 identical_decisions=w, identical_logits=True, first_changed_state=None, finite=True)
            for m, sizes in GEOMETRY for i, w in enumerate(sizes) if w]


def sample(folder, n=8, native=True, projection=None):
    paths = dict(target="/target", dspine="/draft")
    data = dict(examples(n), paths=paths, warm=[[3], [4]], mirrored=native,
                profile="dspine-width" if native else "width")
    if projection is not None:
        from training.reuse.stream_benchmark import GROUP_ARMS
        data.update(grouped=True, controls=list(GROUP_ARMS))
    warm = warm_queue(data["warm"], 4)
    for j, (method, phase) in enumerate(schedule(data["profile"])):
        dest = folder/method
        info = dict(method=method, requests=digest(data), target="target", uuid="card", memory=48,
                    driver="d", host="a", slurm="1", release="rev", gpu="L40", cuda="c", torch="t",
                    phase=phase, begin_ns=100*j+1, end_ns=100*j+90)
        if phase is not None:
            info.update(packages={"p": "1"}, kernel_sha="b"*64, plugin=PLUGIN,
                        options=sgl_options(method.split("/")[1], paths))
            dest = dest/f"phase-{phase}"
            checks = [dict(input_digest=digest(x)) for x in warm]
        else:
            info.update(weights={"dspine": "draft"}, arithmetic=parity(), layouts=passing())
            if projection is not None:
                info["projections"] = projection
            checks = {k: list(map(digest, warm)) for k in data["controls"]}
        dest.mkdir(parents=True)
        with (dest/"timing.jsonl").open("x") as stream:
            for key in sequence(data, method, phase):
                family, policy = key[-1].split("/")
                sec = 1. if policy == "four_expand" else 2.
                ids, extra = [[1, 32] for _ in range(n)], {}
                if family == "sglang":
                    k = int(policy == "dspine")
                    extra = dict(usage=[dict(rounds=k, proposed=k*15, accepted=0)]*n)
                elif family == "slots":
                    if policy in ("individual", "shared", "separate"):
                        policy = "tree4"
                    p = POLICIES[policy]
                    starts = [[i % p.slots, i//p.slots] for i in range(n)]
                    width = [w for j in range(0, n, p.slots)
                             for w in allocation(p, list(range(j, min(j+p.slots, n))))]
                    items = [(t, [[w, 0, 1, 0]]) for t, w in zip(ids, width, strict=True)]
                    extra = evidence(items, starts, starts[-1][-1]+1, policy, 35, {32})
                append(stream, record(data, key, sec, ids, extra, [sec]*n))
        with patch("time.monotonic_ns", return_value=info["end_ns"]):
            finish(dest, info, checks)
    return data


def partial(i, ids):
    return "correct" if i < 2 else "wrong"


class SlotCosts(TestCase):
    def test_totals_and_each_paired_change(self):
        with TemporaryDirectory() as folder:
            data = sample(Path(folder))
            records, info = collect(Path(folder), data)
        self.assertEqual(len(info), 5)
        metrics, pairs, queues, answers = summarize(records, data, partial)
        self.assertEqual((len(queues), len(answers)), (4*11, 4*11*8))
        name = "slots/four_expand"
        summary = next(x for x in metrics if x["method"] == name)
        self.assertEqual(summary["gpu_s_per_correct"], .5)
        self.assertEqual((summary["correct"], summary["wrong"]), (8, 24))
        refs = [r for r in pairs if r["method"] == name and r["subset"] == "all"]
        self.assertEqual(len(refs), 10)
        self.assertEqual({r["reference"] for r in refs}, set(records)-{name})
        for r in refs:
            self.assertEqual((r["correct_saving"], r["exact_output_speedup"]), (.5, 2.))
        records[name][1, "reverse"]["ids"][0][0] = 0
        pairs = summarize(records, data, partial)[1]
        self.assertTrue(all(r["identical_answers"] == 31 and r["exact_output_speedup"] == ""
                            for r in pairs if r["method"] == name and r["subset"] == "all"))

    def test_mixed_ungraded_including_short_tail(self):
        with TemporaryDirectory() as folder:
            data = sample(Path(folder), 30, False)
            records, _ = collect(Path(folder), data)
        metrics, pairs, queues, answers = summarize(records, data, None)
        self.assertTrue(all(r["correct"] == r["gpu_s_per_correct"] == "" for r in metrics))
        self.assertTrue(all(r["correct_saving"] == "" for r in pairs))
        tail = next(r for r in queues if r["method"] == "slots/four_expand")
        self.assertEqual((tail["calls"], tail["checks"], tail["rows"]), (8, 30, 512))
        self.assertEqual((tail["active_2"], tail["active_4"]), (1, 7))
        baseline = [x for x in answers if x["method"] == "transformers/four"]
        self.assertTrue(all(r["endpoint"] == "batch_return" for r in baseline))

    def test_fail_if_capacity_warmup_or_numerics_change(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = sample(folder)
            with self.assertRaises(ValueError):
                collect(folder, dict(data, active_limit=2))
            for path, edit in (
                    ("controlled", lambda r: r["layouts"][0].update(identical_decisions=0)),
                    ("controlled", lambda r: r["arithmetic"][0].update(identical_cache=False)),
                    ("sglang/target/phase-0", lambda r: r["options"].update(max_running_requests=2)),
                    ("sglang/dspine/phase-1", lambda r: r.update(uuid="other"))):
                p = folder/path/"complete.json"
                data0 = read(p)
                changed = deepcopy(data0)
                edit(changed["identity"])
                write_json(p, changed)
                with self.subTest(path=path), self.assertRaises(ValueError):
                    collect(folder, data)
                write_json(p, data0)

    def test_drop_changed_completion_clock_and_work(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = sample(folder)
            records, _ = collect(folder, data)
        key = next(k for k in sequence(data, "controlled", None) if k[-1] == "slots/four15")
        row = records[key[-1]][key[:2]]
        for field in ("finishes", "rows", "owner"):
            r = deepcopy(row)
            if field == "finishes":
                r["finishes"][6] /= 2.
            elif field == "rows":
                r["details"]["summary"]["rows"] += 1
            else:
                r["details"]["starts"][0][0] = 2
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_timing(data, key, r)
