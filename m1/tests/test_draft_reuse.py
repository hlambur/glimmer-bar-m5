"""The first proposal of a branch can reuse the exact projected DFlash prefix."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from draft_reuse import DraftHistory


def overlap(a, b, start):
    n = min(len(a) - 1, len(b))
    return next((i for i in range(start, n) if a[i] != b[i]), n)


def state(tokens, capacity=7):
    t = np.asarray(tokens[-capacity:], dtype=np.float16)[None, None, :, None]
    return {i: (t + i, t - i) for i in range(5)}


class DraftReuse(unittest.TestCase):
    def setUp(self):
        self.cache = DraftHistory(8, 2, overlap)
        self.first = list(range(10))
        self.cache.remember(self.first, state(self.first))

    def verify(self, request, expected, limit=7):
        hidden = np.asarray(request[-limit:])
        before = {0: None}
        tail, cache = self.cache.resume(request, hidden, before)
        self.assertEqual(len(tail), expected)
        if expected == len(hidden):
            self.assertIs(cache, before)
            return
        start = len(request) - expected
        np.testing.assert_array_equal(tail, request[start:])
        for i, (k, v) in cache.items():
            reference = request[max(0, len(request) - 7) : start]
            np.testing.assert_array_equal(k[0, 0, :, 0], np.asarray(reference) + i)
            np.testing.assert_array_equal(v[0, 0, :, 0], np.asarray(reference) - i)

    def test_append_branch_and_exact_retry(self):
        self.verify(self.first + [111, 222], 2)
        self.verify(self.first[:8] + [55, 66], 2)
        self.verify(self.first, 1)
        self.verify([51] + self.first[1:], 7)

    def test_insufficient_coverage_never_invents_rows(self):
        self.verify(self.first[:8], 7)
        self.verify(self.first + list(range(11, 20)), 7)
        self.verify(self.first + [15, 16], 3, limit=3)
        self.verify(self.first + [15, 16], 1, limit=1)
        self.cache = DraftHistory(8, 2, overlap)
        self.cache.remember(self.first, state(self.first, 2))
        self.verify(self.first + [15, 16], 7)

    def test_earlier_anchor_survives_alternating_longer_questions(self):
        for x in (14, 15, 16, 17, 18):
            branch = self.first + [x, x, x, x, x]
            self.cache.remember(branch, state(branch))
        self.verify(self.first + [30, 31], 2)
        self.verify(self.first + [18, 18, 18, 18, 18, 33], 1)

    def test_preserves_snapshot_when_the_generator_rebinds_layers(self):
        cache = state(self.first)
        self.cache = DraftHistory(8, 2, overlap)
        self.cache.remember(self.first, cache)
        cache.update(state([5, 9, 19]))
        self.verify(self.first + [30, 31], 2)

    def test_a_new_document_replaces_old_anchors(self):
        for i in range(15):
            doc = [30 + i] * 13
            self.cache.remember(doc, state(doc))
        self.verify(doc + [10], 1)
        self.verify(self.first + [30, 31], 7)
        self.assertLessEqual(len(self.cache.entries), 2)
