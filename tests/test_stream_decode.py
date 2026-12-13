"""Check admission, cache isolation, dense branching, EOS and answer ownership."""
from copy import deepcopy
from unittest import TestCase

import torch

from test_paired_decode import Engine, Script
from training.reuse.admission import schedule
from training.reuse.paired_decode import POLICIES, generate as generate_pair
from training.reuse.stream_decode import generate, check


def init(policy):
    if policy == "serial":
        return (None, None)
    width = 15 if policy == "chain" else 63 if policy in ("clipped", "expand") else 31
    return (Script(width), Script(width))


def run(policy, starts, refill, limit=35):
    prompts = [torch.tensor([[i, x]]) for i, x in enumerate(starts)]
    events = []
    result, owners, calls = generate(Engine(), prompts, init(policy), policy, limit, {32},
                                     refill=refill, audit=True, finished=events.append)
    report = check(result, owners, calls, limit, {32}, policy, refill)
    return result, owners, report, events


class StreamTests(TestCase):
    def test_two_requests_match_existing_decoder_including_every_branch(self):
        for policy in POLICIES:
            for starts in ([4, 28], [30, 2], [31, 0], [31, 31]):
                prompts = [torch.tensor([[i, x]]) for i, x in enumerate(starts)]
                baseline = generate_pair(Engine(), prompts, init(policy), policy, 35,
                                         {32}, joint=True, audit=True)
                for refill in (True, False):
                    actual, _, summary, _ = run(policy, starts, refill)
                    self.assertEqual(baseline, (actual, summary["calls"]))

    def test_owner_recycling_keeps_history_and_answer_order(self):
        starts = [31, 3, 28, 31, 30, 12, 17, 1, 31]
        for policy in POLICIES:
            for refill in (True, False):
                actual, owners, stats, events = run(policy, starts, refill)
                self.assertEqual([ids for ids, _ in actual], [list(range(x+1, 33)) for x in starts])
                self.assertEqual(sorted(events), list(range(len(starts))))
                self.assertEqual(stats["checks"], 2*stats["shared"]+stats["solo"])
                self.assertEqual(stats["calls"], stats["shared"]+stats["solo"])
                self.assertEqual(owners[0], (0, 0))
                self.assertEqual(owners[1], (0 if refill else 1, 0))

    def test_schedule_is_reproduced_from_lengths(self):
        for policy in POLICIES:
            for refill in (True, False):
                _, owners, stats, _ = run(policy, [27, 4, 21, 17, 10, 1], refill)
                predicted = schedule(stats["lengths"], refill)
                self.assertEqual(owners, [r[:2] for r in predicted])
                self.assertEqual(stats["calls"], max(t for _, _, t in predicted))

    def test_simultaneous_completion_and_no_checks(self):
        for refill in (True, False):
            rows, owners, stats, events = run("serial", [5, 8, 7], refill, limit=1)
            self.assertEqual((stats["calls"], events), (0, [0, 1, 2]))
            self.assertEqual(rows, [([6], []), ([9], []), ([8], [])])
            self.assertEqual(owners, [(0, 0), (0 if refill else 1, 0), (0, 0)])

    def test_expansion_waits_for_the_last_active_request(self):
        _, _, tied, _ = run("expand", [30, 9, 1, 21], True)
        self.assertEqual(tied["solo"], 0)
        rows, owners, stats, _ = run("expand", [30, 8, 30, 31], True)
        self.assertGreater(stats["solo"], 0)
        widths = [s[0] for _, steps in rows for s in steps]
        self.assertEqual(widths.count(63), stats["solo"])
        changed = deepcopy(rows)
        changed[0][1][0][0] = 63
        for r, s, n in ((changed, owners, stats["calls"]),
                        (rows, owners[::-1], stats["calls"]),
                        (rows, owners, stats["calls"]+1)):
            with self.assertRaises(ValueError):
                check(r, s, n, 35, {32}, "expand", True)
