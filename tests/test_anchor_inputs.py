"""Check the selected development membership, all paths and both model identities."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from training.candidate_retention import sha_file
from training.reuse import anchor_inputs as mod
from training.reuse.anchor_probe import compare


def save(dest, value):
    dest.write_text(json.dumps(value))
    return sha_file(dest)


def dataset(out):
    inputs = [[i+30] for i in range(24)]
    requests = save(out/"requests.json", dict(inputs=inputs))
    log = out/"controlled/timing.jsonl"
    log.parent.mkdir()
    with log.open("x") as f:
        for i, prompt in enumerate(inputs):
            for rep in range(2):
                f.write(json.dumps(dict(index=i, repeat=rep, method=mod.SERIAL,
                                       ids=[7]+[i]*7, input_digest=mod.digest(prompt)))+"\n")
    with patch.object(mod, "SOURCE", {"requests.json": requests, "controlled/timing.jsonl": sha_file(log)}):
        return mod.baseline(out)


def sample(i):
    row = dict(start=0, guesses=[i]*7, available=7, hits=7, advance=7)
    return {mode: [row] for mode in mod.VIEWS}


def chain_files(folder, pairs):
    from training.reuse.matched_calls import audit
    for s in range(mod.SHARDS):
        ids = list(range(s, 24, mod.SHARDS))
        part = folder/f"part-{s:02}"
        part.mkdir()
        sig = dict(study=mod.FROZEN, trial=mod.PROTOCOL, release=mod.CHAIN_RELEASE, hashes=mod.HASHES,
                   threads=16, stride=mod.STEP)
        path = part/"chains.jsonl"
        with path.open("x") as stream:
            for i in ids:
                prompt, answer = pairs[i]
                details = {k: sample(i) for k in mod.ORDER}
                totals = {k: {v: audit(steps, answer, fixed=v=="common") for v, steps in t.items()}
                          for k, t in details.items()}
                row = dict(signature=sig, answer=mod.digest(answer), index=i, length=len(answer),
                           teacher=dict(choices=mod.digest(answer), departures=[]), prompt=mod.digest(prompt),
                           totals=totals, sha256=save(part/f"{i:02}.json", details))
                stream.write(json.dumps(row)+"\n")
        save(part/"complete.json", dict(indices=ids, signature=sig, sha256=sha_file(path)))


def independent(folder, pairs, subset):
    meta, rows = {}, []
    for i in mod.PANEL:
        prompt, answer = pairs[i]
        data = {key: {v: dict(native=tr, graph=tr) for v, tr in sample(i).items()} for key in mod.WEIGHTS}
        meta[i] = dict(teacher=subset[i][0], prompt=mod.digest(prompt), answer=mod.digest(answer),
                       sha256=save(folder/f"{i:02}.json", data))
        for model, modes in data.items():
            for mode, logs in modes.items():
                d = mod.agreement(logs["graph"], logs["native"], answer, mode=="common")
                rows.append(dict(prompt=i, length=len(answer), model=model, mode=mode, **d))
    path = folder/"comparison.csv"
    path.write_text(mod.export(rows))
    save(folder/"complete.json", dict(weights=mod.WEIGHTS, threads=16, files=meta,
         release=mod.NATIVE, teacher_study=mod.FROZEN, sha256=sha_file(path)))


class Reconstruction(unittest.TestCase):
    def test_frozen_inputs(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            pairs = dataset(out)
            chain_files(out, pairs)
            hashes, methods, subset = mod.local(out, pairs)
            self.assertEqual(len(hashes), 6)
            self.assertEqual(compare(methods)[0][0]["distinct_blocks"], 24)
            independent(out, pairs, subset)
            probes, repeat = mod.reference(out, pairs, subset)
            self.assertEqual(len(probes), 8)
            self.assertEqual(len(repeat), 16)
            self.assertTrue(all(r["identical_proposals"] for r in repeat))
            for p in ("part-05/05.json", "03.json"):
                (out/p).write_text("{}")
            with self.assertRaises(ValueError):
                mod.local(out, pairs)
            with self.assertRaises(ValueError):
                mod.reference(out, pairs, subset)
