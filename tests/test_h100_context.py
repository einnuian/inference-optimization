import unittest
from unittest.mock import patch

from training.reuse import h100_context as ctx


def row(family, conversation, n, token, answer=10):
    return dict(group_id=family, conversation_id=conversation, source="chat",
                prompt_ids=[token]*n, completion_ids=[2]*answer)


class Histories(unittest.TestCase):
    @patch.object(ctx, "validation_cut", return_value=[2])
    def test_filter_before_following_any_model(self, cut):
        rows = [row("a", 1, 4, 1), row("a", 2, 3, 2), row("b", 1, 5, 3),
                row("c", 4, 4, 1), row("d", 5, 2, 1, 8), row("e", 6, 2, 3, 9)]
        chosen, = ctx.cases(rows, {0})
        item, ids = chosen
        self.assertEqual(item["index"], 5)
        self.assertEqual(ids, [3, 3, 2, 2])
        self.assertEqual(cut.call_count, 2)

    @patch.object(ctx, "validation_cut", return_value=[0])
    def test_bucket_by_confirmed_history(self, _):
        sizes = (2, 512, 513, 2048, 2049, 4096, 4097, 8185)
        rows = [row(i//2, i, n, 1) for i, n in enumerate(sizes)]
        checks = [r for r, ids in ctx.cases(rows, set())]
        self.assertEqual([r["bucket"] for r in checks], [b for b in ctx.LIMITS for _ in range(2)])
        summary = ctx.inventory(checks)
        self.assertEqual((summary["turns"], summary["families"]), (8, 4))
        self.assertEqual(summary["buckets"]["8192"]["families"], 1)
        self.assertEqual(summary["prefixes"], 8)

    @patch.object(ctx, "validation_cut", return_value=[-1])
    def test_reject_future_or_negative_cut(self, _):
        with self.assertRaisesRegex(ValueError, "cut"):
            list(ctx.cases([row(1, 1, 3, 3)], set()))
