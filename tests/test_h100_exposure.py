"""Check the supervision count independently of signed-stream chunking."""
import unittest

import numpy as np

from training.reuse.h100_exposure import account, represented, row_totals


class ExposureTests(unittest.TestCase):
    def test_spans_gaps_and_partial_last_chunk(self):
        rng = np.random.default_rng(42)
        stream, index, expected = [], [], []
        for source in range(75):
            stream.extend([-10] * (source % 5))
            mask = [True, True] + (rng.random(1 + source) > .3).tolist()
            spans = [i for i, flag in enumerate(mask) if flag and (i == 0 or not mask[i-1])]
            pairs = [i for i in range(len(mask)-1) if mask[i] and mask[i+1]]
            labels = sum(all(mask[i+1:i+j+1]) for i in pairs
                         for j in range(1, min(8, len(mask)-i)))
            expected.append([len(spans), sum(mask), len(pairs), labels])
            index.append([len(stream), len(mask), source, len(spans), 0])
            stream.extend(-1 if flag else 0 for flag in mask)
        for chunk in (1, 2, 7, 75, 512):
            rows = row_totals(np.asarray(stream), np.asarray(index), chunk=chunk)
            np.testing.assert_array_equal(rows, expected)

    def test_cap_limits_anchors_only(self):
        stream = np.full(1025, -1)
        index = np.array([[0, 1025, 0, 1, 0]])
        counts = account(index, row_totals(stream, index))
        self.assertEqual(counts["assistant_tokens"], 1025)
        self.assertEqual(counts["adjacent_pairs"], 1024)
        self.assertEqual(counts["sampled_starts"], 512)
        self.assertEqual(counts["expected_valid_labels"], (7 * 1024 - 21) / 2)

    def test_invalid_slices_and_empty_supervision(self):
        for index in ([[0, 4], [3, 1]], [[-1, 1]], [[3, 2]], [[2, 0]]):
            with self.assertRaises(ValueError):
                row_totals(np.ones(4), np.array(index))
        with self.assertRaises(ValueError):
            account(np.array([[0, 2, 0, 1, 0]]), np.array([[1, 1, 0, 0]]))

    def test_exact_duplication_and_sampling_without_replacement(self):
        # Matching signed tokens share positions. Changing only the mask separates two sequences.
        tokens = np.full(3 * 1025, -1, dtype="<i4")
        tokens[-1] = 0
        index = np.array([[0, 1025], [1025, 1025], [2050, 1025]])
        counts = row_totals(tokens, index)
        result = represented(tokens, index, counts, np.array([1, 2, 1]))
        self.assertEqual(result["distinct_signed_sequences"], 2)
        self.assertEqual(result["expected_distinct_starts"], 1024 * (1 - .5**3) + 512)
        self.assertEqual(result["eligible_starts"], 2047)
        self.assertEqual(result["max_presentations"], 3)
        self.assertEqual(result["distinct_assistant_tokens"], 2049)
        with self.assertRaises(ValueError):
            represented(tokens, index, counts, np.array([-1, 0, 1]))
