"""Exercise every four-request CUDA layout using small CPU fixtures."""
from copy import deepcopy
from itertools import combinations, permutations
from unittest import TestCase
from unittest.mock import patch

import torch

from test_static_qwen import TinyQwen
from training.reuse import slot_graph as g
from training.reuse.paired_qwen import TreeQwen
from training.reuse.slot_decode import POLICIES, allocation


def passing():
    return [dict(layout=i, owner=o, prefix=g.LENGTHS[o], width=w, routed=t, finite=True,
                 identical_decisions=w, first_changed_state=None, identical_cache=True, identical_logits=True)
            for i, group in enumerate(g.layouts()) for o, w, t in group]


class LayoutTests(TestCase):
    def test_coverage_by_policy_and_oldest_request(self):
        keys = list(g.layouts())
        self.assertEqual((len(keys), len(set(keys))), (71, 71))
        self.assertEqual(sum(len(k) for k in keys), 152)
        self.assertEqual(sum(sum(k[1] for k in group) for group in keys), 2592)
        for group in keys:
            self.assertLessEqual(sum(k[1] for k in group), 64)
            self.assertEqual(sorted(set(x[0] for x in group)), [x[0] for x in group])
        for policy in POLICIES.values():
            for n in range(1, policy.slots+1):
                for slots in combinations(range(policy.slots), n):
                    for indices in permutations(range(n)):
                        tree = policy.decoder in ("short_tree", "expand")
                        key = tuple((o, w+1, tree) for o, w in zip(slots, allocation(policy, indices)))
                        self.assertIn(key, keys)

    @torch.inference_mode()
    def test_replay_private_requests_and_storage(self):
        torch.manual_seed(341)
        engine = g.PairedQwen(TinyQwen().eval(), 128, fixed=False, owners=4)
        prompts = [torch.randint(40, (1, 12)) for _ in range(2)]
        def prefill(bank, ids, positions, *args, **kwargs):
            return bank.step(ids, positions[0])
        with patch.object(g, "LENGTHS", (12, 3, 63, 64)), patch.object(TreeQwen, "__call__", prefill):
            for layout in g.layouts():
                self.assertEqual(engine.key([g.block(engine, *x) for x in layout], 4), layout)
            records = g.replay(engine, prompts)
            self.assertEqual(len(records), 152)
            self.assertTrue(all(r["finite"] and r["identical_decisions"] == r["width"] for r in records))

    def test_require_unchanged_states_cache_and_decisions(self):
        results = passing()
        g.validate(results)
        with self.assertRaises(ValueError):
            g.validate(results[:-1])
        for field, value in (("prefix", 0), ("owner", -1), ("layout", 0), ("finite", False),
                             ("identical_decisions", True), ("identical_logits", False),
                             ("identical_cache", False), ("first_changed_state", 2)):
            changed = deepcopy(results)
            changed[-1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                g.validate(changed)
