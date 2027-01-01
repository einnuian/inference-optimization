"""Check all inputs, matrix shapes and concurrent subsets independently."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch

from training.reuse import packet_system as systems
from training.reuse.packet_checks import LENGTHS, MULTI, PRODUCTS, products, validate
from training.reuse.packet_layout import CAPACITY
from training.reuse.verified_arms import FIXED


class Qualify(unittest.TestCase):
    def test_registered(self):
        self.assertEqual(len(systems.METHODS), 7)
        self.assertEqual(len(systems.USED), 5)
        self.assertEqual(set(systems.USED), set(systems.METHODS.values()))
        with (patch.object(systems, "location", return_value=("p", "prefix", FIXED[4608])),
              patch.object(systems, "read_compact", return_value=("prefix", NS(c=NS(slots=7)), FIXED[4608])),
              patch.object(systems, "requests") as req,
              patch.object(systems, "resolve_peer", return_value=("x", None, "r"))):
            args = NS(root="root", study="study")
            request = dict(labels=list("0123"), inputs=[[4], [5], [6], [7]], warm=[[1], [2]], cap=2048,
                           paths={"dspine": "d"}, mirrored=True)
            req.return_value = dict(request)
            data, compact = systems.register(args)
            req.assert_called_once_with("root", "study", 4, "dspine-depth", mirrored=True)
            self.assertEqual(data["weights"], {"dspine": "d", "xpress": "r", "matched-4608": FIXED[4608]})
            for extra in (dict(labels=list("4567")), dict(warm=[list(range(CAPACITY))]), dict(cap=256)):
                req.return_value = {**request, **extra}
                with self.assertRaises(ValueError):
                    systems.register(args)

    def test_qualify_all_subsets(self):
        rows = [dict(width=n, routed=tree, prefix=LENGTHS[i], owner=i, owners=list(g),
                     identical_decisions=n, first_changed_state=None, identical_cache=True, identical_logits=True)
                for n, tree in systems.USED for g in MULTI for i in g]
        self.assertEqual(len(rows), 140)
        validate(rows, systems.USED)
        with self.assertRaises(ValueError):
            validate(rows[:-1], systems.USED)
        for key in ("identical_decisions", "first_changed_state", "identical_cache", "identical_logits"):
            with self.assertRaises(ArithmeticError):
                validate([dict(rows[0], **{key: 0})] + rows[1:], systems.USED)

    def test_projection(self):
        proj = NS(weight=torch.zeros(3, 4))
        layer = NS(self_attn=NS(q_proj=proj, k_proj=proj), mlp=NS(up_proj=proj, down_proj=proj))
        engine = NS(target=NS(model=NS(layers=[layer]), get_output_embeddings=lambda: proj),
                    banks=[NS(linear=lambda x, m: x[..., :3])])
        self.assertEqual(products(engine), [[key, n, 3, 4] for key in PRODUCTS for n in (65, 96, 128)])
        engine.banks[0].linear = lambda x, m: x[..., :3] + int(x.size(1) > 64)
        with self.assertRaises(ArithmeticError):
            products(engine)

    def test_projection_override(self):
        modules = [torch.nn.Linear(4, n, bias=False) for n in range(1, 6)]
        query, key, up, down, vocabulary = modules
        layer = NS(self_attn=NS(q_proj=query, k_proj=key), mlp=NS(up_proj=up, down_proj=down))
        engine = NS(target=NS(model=NS(layers=[layer]), get_output_embeddings=lambda: vocabulary))
        calls = []

        def project(x, module):
            calls.append((module, x.size(1)))
            return (x.unsqueeze(-2) * module.weight).sum(-1)

        rows = (65, 96, 128)
        self.assertEqual(products(engine, linear=project),
                         [[label, n, i, 4] for i, label in enumerate(PRODUCTS, 1) for n in rows])
        self.assertEqual(calls, [(module, n) for module in modules for n in (16,) * 8 + rows])

        def changed(x, module):
            output = project(x, module)
            if module is vocabulary and x.size(1) == 65:
                output[:, 64] += 1
            return output

        with self.assertRaisesRegex(ArithmeticError, "vocabulary/65"):
            products(engine, linear=changed)
