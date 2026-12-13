"""Run the CPU concurrency entry point with a deterministic arithmetic fixture."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_paired_decode import Bank, Engine, Script
from test_slot_decode import ShortTree
from training.reuse import slot_probe as s
from training.reuse.slot_decode import SHORT, WIDE
from training.reuse.summarize import checked_lines


def new_draft(weights, name, model, target):
    if model == SHORT:
        return ShortTree(31)
    return Script(63 if model == WIDE else 15)


class ProbeTests(TestCase):
    def test_all_responses_reconstruct(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d)
            args = SimpleNamespace(root=root, math=root, out=root/"results")
            (root/"generation_config.json").write_text(json.dumps(dict(eos_token_id=[32])))
            prompts = [[i, v] for i, v in enumerate([30, 8, 17, 11, 21, 13, 22, 4])]
            engine = Engine()
            engine.banks.extend([Bank(), Bank()])
            values = dict(source=None, snapshot=root, math_inputs=(prompts, None),
                          target_model=None, PairedQwen=engine,
                          load_rival=(None, s.catalog()["models"]["dspine"]["revision"]),
                          probe=[dict(identical_decisions=16, width=16)])
            for k, value in values.items():
                stack.enter_context(patch.object(s, k, return_value=value))
            stack.enter_context(patch.dict(s.os.environ, REUSE_COMMIT="cpu-test"))
            stack.enter_context(patch.object(s, "PAIR_CAP", 35))
            stack.enter_context(patch.object(s.torch, "get_num_threads", return_value=16))
            stack.enter_context(patch.object(s, "GraphDraft", new_draft))
            stack.enter_context(patch.object(s, "ordinary", side_effect=lambda net, p, c, e:
                                             list(range(int(p[0, 1])+1, 33))))
            s.run(args)
            record = s.read(args.out/"complete.json")
            for key in ("inputs", "checks"):
                self.assertEqual(record[key], s.sha_file(args.out/(key+".json")))
            r = checked_lines(args.out/"records.jsonl", record["records"])
            self.assertEqual(len(r), 9)
            for row, k in zip(r[1:], s.POLICIES, strict=True):
                self.assertEqual(row["policy"], k)
                self.assertEqual(row["ids"], r[0]["ids"])
                s.verify(row["ids"], row["details"], k, s.PAIR_CAP, {32})
