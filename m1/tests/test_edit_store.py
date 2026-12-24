"""A changed suffix, a gap or a short read may never produce stale KV."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import rolling_archive


def state(ids, end, batch=8):
    lo = max(0, end - 7 - batch)
    values = np.cumsum(ids[:end]).astype(np.float16)[lo:].reshape(1, 1, -1, 1)
    values = values + np.arange(8, dtype=np.float16).reshape(1, 2, 1, 4)
    global_keys = np.arange(end).reshape(1, 1, end, 1)
    return {0: (values, values + 1), 1: (values - 3, values + 9), 3: (global_keys, global_keys + 1)}


def archive(ids, start=0, old=None):
    book = rolling_archive.FileArchive(ids, 8, np)
    if old:

        def overlap(a, b, unused):
            return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a) - 1, len(b)))

        start, cache, _, _ = book.resume(old, (0, {}, [], {}), overlap)
        assert start == 72
        for layer in (0, 1, 3):
            np.testing.assert_array_equal(cache[layer], state(ids, start, 0)[layer])
    for i in range(start, len(ids), 5):
        end = min(len(ids), i + 5)
        book.capture(end, state(ids, end, end - i), force=end == len(ids))
    book.finish(state(ids, len(ids)))
    return book


class TestEditStore(unittest.TestCase):
    def setUp(self):
        self.assertTrue(
            hasattr(rolling_archive, "FileArchive"), "No disk-backed window recovery available"
        )

    def test_arbitrary_rewind_after_edit(self):
        initial = [1, 2] * 56
        changed = initial[:72] + [7, 3, 9] * 17
        a = archive(initial)
        b = archive(changed, old=a)
        self.addCleanup(b.file.close)
        for end in range(1, len(changed) + 1):
            kv = b.recover(end)
            for layer in (0, 1, 3):
                np.testing.assert_array_equal(kv[layer], state(changed, end, 0)[layer])
        stat = os.fstat(b.file.fileno())
        self.assertEqual(stat.st_nlink, 0)
        self.assertEqual(stat.st_mode & 0o077, 0)
        self.assertEqual(stat.st_size, len(changed) * 2 * 2 * 2 * 4 * 2)

    def test_hundreds_of_verified_tokens_can_be_edited_between_turns(self):
        ids = [1] * 100
        a = archive(ids)
        self.addCleanup(a.file.close)
        self.assertTrue(
            hasattr(a, "append_verified"), "Generated code beyond the sliding window is lost"
        )
        # The sequence grows in verified blocks. The last unverified proposal
        # and any siblings are absent from both the committed IDs and K/V.
        for step in range(50):
            ids.extend([2, 5, 7])
            a.append_verified(ids, state(ids, len(ids), 0))
        for end in [106, 137, 194, 221]:
            restored = a.recover(end)
            self.assertIsNotNone(restored)
            for layer in (0, 1, 3):
                np.testing.assert_array_equal(restored[layer], state(ids, end, 0)[layer])

    def test_gap_and_truncation_do_not_return_partial_state(self):
        ids = [1, 2] * 60
        a = archive(ids, 80)
        self.addCleanup(a.file.close)
        self.assertIsNone(a.recover(60))
        self.assertIsNone(a.recover(79))
        np.testing.assert_array_equal(a.recover(118)[0], state(ids, 118, 0)[0])
        a.file.truncate(7)
        with self.assertLogs(level="WARNING") as warnings:
            self.assertIsNone(a.recover(118))
        self.assertIn("incomplete history read", warnings.output[0])

    def test_retiring_a_prompt_releases_its_unlinked_file(self):
        import gc

        a = archive([1, 2] * 60)
        handle = a.file
        self.addCleanup(handle.close)
        del a
        gc.collect()
        self.assertTrue(handle.closed)

    def test_archive_write_failure_is_only_a_cache_miss(self):
        ids = [1] * 80
        a = archive(ids)
        a.file.close()
        with self.assertLogs(level="WARNING"):
            a.capture(87, state(ids + [2] * 7, 87), force=True)
        self.assertIsNone(a.recover(45))
        self.assertFalse(a.parts)
