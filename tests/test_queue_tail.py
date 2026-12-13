"""Reconstruct intervals between matched host completion events."""
from copy import deepcopy
from unittest import TestCase

from training.reuse.queue_tail import compare, segment


def entry(widths, finishes):
    n = len(widths)
    steps = [[[w, advance-1, advance, 0] for w, advance in row] for row in widths]
    return dict(details=dict(steps=steps, starts=[[i, 0] for i in range(n)]),
                ids=[[1]*(1+sum(s[2] for s in p)) for p in steps], finishes=finishes,
                endpoint="host_tokens", seconds=max(finishes)+1)


class TailTests(TestCase):
    def setUp(self):
        start = [(31, 1)]
        self.a = entry([start, start+[(31, 2), (31, 2)]], [3., 5.])
        self.b = entry([start, start+[(63, 4)]], [4., 5.5])

    def test_interval_excludes_prompt_and_endpoint_overhead(self):
        row = compare(self.a, self.b, 2)
        self.assertEqual(row["status"], "eligible")
        self.assertEqual(row["fixed_cut"], 1)
        self.assertEqual(row["fixed_tokens"], 4)
        self.assertEqual(row["fixed_rows"], 64)
        self.assertEqual(row["expanded_rows"], 64)
        self.assertEqual(row["fixed_seconds"], 2.)
        self.assertEqual(row["expanded_seconds"], 1.5)
        self.assertEqual(row["break_even_ratio"], 2.)
        self.assertEqual(row["mean_step_ratio"], 1.5)
        self.assertEqual(row["interval_saving"], .25)
        del self.a["finishes"]
        with self.assertRaises(ValueError):
            compare(self.a, self.b, 2)
        del self.b["finishes"]
        self.assertEqual(compare(self.a, self.b, 2)["interval_saving"], "")

    def test_ties_and_prefill_at_the_boundary(self):
        r = entry([[(15, 1)]]*4, [2.]*4)
        self.assertEqual(compare(r, r, 4)["status"], "joint_finish")
        r = entry([[(15, 1)]]*2+[[(15, 2), (15, 1)]]*2, [2., 2.1, 3., 3.2])
        self.assertEqual(compare(r, r, 4)["fixed_seconds"], 3.2-2.1)
        # Both earlier requests finish at step one. The final request has
        # a prompt at this boundary and its prefill time cannot be removed.
        r = entry([[(31, 1)]]*3, [2., 2.1, 3.])
        r["details"]["starts"][2] = [0, 1]
        self.assertEqual(compare(r, r, 2)["status"], "prompt_at_boundary")

    def test_reject_mismatched_outputs_or_prefixes_and_ambiguous_clock(self):
        changed = deepcopy(self.b)
        changed["details"]["steps"][0][0][1] = 1
        self.assertEqual(compare(self.a, changed, 2)["status"], "changed_prefix")
        changed = deepcopy(self.b)
        changed["ids"][1][-1] = 2
        self.assertEqual(compare(self.a, changed, 2)["status"], "changed_output")
        self.assertEqual(compare(self.a, changed, 2)["interval_saving"], "")
        self.b["finishes"] = [2., 2.]
        self.assertEqual(compare(self.a, self.b, 2)["status"], "unresolved_clock")
        self.b["endpoint"] = "queue_return"
        with self.assertRaises(ValueError):
            segment(self.b, 2)
