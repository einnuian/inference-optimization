"""Validate the context boundary and the match to the frozen panel."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact import TOY, Frozen
from training.reuse import score_context as c


class ScoreContexts(TestCase):
    def test_exact_prefix_including_very_short_context(self):
        teacher = Frozen().bfloat16()
        tokens = torch.tensor([2, 4, 1, 3, 2, 8, 1])
        for n in (2, 4, 7):
            ids = tokens[:n]
            got = c.context(teacher, ids, TOY)
            expected = c.extract(teacher.model(tokens[None, :n-1]), TOY)
            for a, b in zip(got, expected, strict=True):
                self.assertTrue(torch.equal(a, b[-4:]))
                self.assertEqual(a.untyped_storage().nbytes(), a.numel()*a.element_size())
            other = ids.clone()
            other[-1] += 1
            for a, b in zip(got, c.context(teacher, other, TOY), strict=True):
                self.assertTrue(torch.equal(a, b))
        with self.assertRaises(ValueError):
            c.context(teacher, tokens[:1], TOY)

    def test_check_row_identity_layers_and_length(self):
        states = [torch.randn(4, 12, dtype=torch.bfloat16) for _ in range(3)]
        label = dict(panel="selection", id="one", start=80)
        row = dict(label, states=states, same=[True, False])
        c.check([row], [label], TOY)
        for key in ("id", "start", "states", "nan", "same"):
            d = deepcopy(row)
            if key == "nan":
                d["states"][0][0, 0] = float("nan")
            elif key == "states":
                d[key].pop()
            elif key == "same":
                d[key] = [True]
            else:
                d[key] = "other"
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.check([d], [label], TOY)

    def test_only_selection_for_training(self):
        teacher = Frozen().bfloat16()
        items = []
        for i, p in enumerate(("selection", "additional")):
            prefix = torch.tensor([4, 6, 8, 10+i])
            label = dict(id=str(i), panel=p, start=3)
            frame = dict(memory=c.context(teacher, prefix, TOY)[:-1], greedy=[2, 4+i])
            items.append((prefix, frame, label))
        basic, check = c.context, c.check
        with (TemporaryDirectory() as tmp, patch.dict("os.environ", REUSE_COMMIT="1"*40),
              patch.object(c, "target_model", return_value=teacher), patch.object(c, "snapshot"),
              patch.object(c, "COUNTS", {"selection": 1, "additional": 1}),
              patch.object(c, "context", lambda teacher, prefix: basic(teacher, prefix, TOY)),
              patch.object(c, "examples", lambda *args: iter(items)),
              patch.object(c, "check", lambda r, l: check(r, l, TOY)),
              patch("torch.get_num_threads", return_value=16)):
            args = SimpleNamespace(root=None, out=Path(tmp)/"out", features=None)
            c.run(args, None)
            p = c.panels(args.out, None, None)
            self.assertEqual(p["additional"][0][2].tolist(), [2, 5])
            (args.out/"additional.pt").write_bytes(b"changed")
            self.assertEqual(list(c.panels(args.out, None, None, selection_only=True)), ["selection"])
            with self.assertRaises(ValueError):
                c.panels(args.out, None, None)
            items[0][0][0] += 1
            with self.assertRaisesRegex(ValueError, "confirmed"):
                c.panels(args.out, None, None, selection_only=True)
