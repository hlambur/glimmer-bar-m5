"""Check complete rolling histories and edit chains against fresh slices on CPU."""

import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from rolling_archive import Archive


class CPU:
    contiguous = staticmethod(np.ascontiguousarray)
    concatenate = staticmethod(np.concatenate)

    @staticmethod
    def eval(x):
        pass


class View:
    def __init__(self, keys, end):
        self.keys = keys
        self.end = end

    def shorter(self, end):
        assert 0 <= end <= self.end
        return View(self.keys, end)


def match(prompt, tokens, start):
    end = min(len(prompt) - 1, len(tokens))
    return next((j for j in range(start, end) if prompt[j] != tokens[j]), end)


def kv_at(tokens, window, end, batch=0):
    # Encode causal dependence by cumulative sum. A stale value can be
    # detected even if the input token at that position has not changed.
    series = np.cumsum(tokens[:end], dtype=np.int64).reshape(1, 1, -1, 1)
    tail = series[:, :, max(0, end - batch - window + 1) :]
    return {
        0: (tail, tail + 17),
        1: (tail * 3, tail - 4),
        3: View(series, end),
        7: (series, series + 5),
    }


def append(book, pos=0, sizes=(8,)):
    i = 0
    n = len(book.prompt)
    while pos < n:
        batch = min(sizes[i % len(sizes)], n - pos)
        pos += batch
        book.capture(pos, kv_at(book.prompt, book.window, pos, batch), force=pos == n)
        i += 1
    book.finish(kv_at(book.prompt, book.window, n))
    return book


class TestArchive(unittest.TestCase):
    def check_history(self, tokens, window, recovered, end):
        want = kv_at(tokens, window, end)
        self.assertEqual(set(recovered), set(want))
        self.assertEqual(recovered[3].end, end)
        self.assertTrue(np.array_equal(recovered[3].keys[:, :, :end], want[3].keys))
        for layer in (0, 1, 7):
            for t, gold in zip(recovered[layer], want[layer]):
                self.assertTrue(np.array_equal(t, gold), (layer, end, t.shape, gold.shape))

    def test_ragged(self):
        for sizes in ((4,), (7, 11, 3), (31, 1, 3), (40,)):
            inp = list(range(485))
            book = append(Archive(inp, 32, CPU), sizes=sizes)
            for pos in range(1, len(inp) + 1):
                self.check_history(inp, 32, book.recover(pos), pos)
            self.assertFalse(book.recover(0))
            self.assertFalse(book.recover(486))

    def test_repeated_edits_and_truncations(self):
        rng = random.Random(415)
        inp = list(range(713))
        old = append(Archive(inp, 32, CPU))
        for _ in range(90):
            cut = rng.randint(2, len(inp))
            inp = inp[:cut] + [rng.randint(2000, 5000) for j in range(rng.randrange(1, 500))]
            fresh = Archive(inp, 32, CPU)
            pos, kv, hidden, draft = fresh.resume(old, (0, {}, [], {}), match)
            allowed = min(cut, len(inp) - 31)
            self.assertEqual(pos, allowed if allowed >= 64 else 0)
            if pos:
                self.check_history(inp, 32, kv, pos)
                self.assertEqual((hidden, draft), ([], {}))
            old = append(fresh, pos, (11, 2, 13))
            for pos in {1, cut, len(inp), rng.randint(1, len(inp))}:
                self.check_history(inp, 32, old.recover(pos), pos)

    def test_skipped_assistant_history_fails_closed(self):
        old = append(Archive(list(range(120)), 32, CPU))
        new = Archive(list(range(283)), 32, CPU)
        best = (227, kv_at(new.prompt, 32, 227), ["keep"], {0: "kept"})
        self.assertIs(new.resume(old, best, match), best)
        append(new, 227)
        self.assertIsNone(new.recover(170))
        self.assertIsNone(new.recover(226))
        for end in (1, 110, 227, 250, 283):
            self.check_history(new.prompt, 32, new.recover(end), end)

    def test_dense_followups_coalesce(self):
        inp = list(range(100))
        old = append(Archive(inp, 32, CPU))
        for j in range(80):
            inp = inp + [100 + j, 181 + j]
            new = Archive(inp, 32, CPU)
            pos = len(inp) - 2
            best = (pos, kv_at(inp, 32, pos), [123], {5: "yes"})
            self.assertIs(new.resume(old, best, match), best)
            old = append(new, pos)
        self.assertLess(len(old.parts), 13)
        for end in range(1, len(inp) + 1):
            self.check_history(inp, 32, old.recover(end), end)
