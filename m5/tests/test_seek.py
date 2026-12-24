import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from seek import Book


class View:
    def __init__(self, end):
        self.end = end

    def shorter(self, end):
        assert 0 <= end <= self.end
        return View(end)


def matched(a, b, start):
    hi = min(len(a) - 1, len(b))
    if a[:start] != b[:start] or hi < start:
        return 0
    return next((i for i in range(start, hi) if a[i] != b[i]), hi)


def make(prompt, stride=1024, slots=5, prior=None, start=0):
    b = Book(prompt, stride, slots, prior or [])
    b.next = (start // b.step + 1) * b.step
    draft = {6: start}
    for i in range(start + 256, len(prompt), 256):
        draft[6] = i
        b.capture(i, {0: i, 3: View(i)}, [i], draft)
    b.finish({0: len(prompt), 3: View(len(prompt))})
    return b


class TestSeek(unittest.TestCase):
    def test_new_and_edited(self):
        rng = random.Random(5200)
        for n in (512, 1024, 2048, 19300, 258049):
            base = list(range(n))
            book = make(base)
            self.assertLessEqual(len(book.points), 5)
            for cut in [0, n - 1, n] + [rng.randrange(n) for _ in range(20)]:
                new = base[:cut] + [-35, -13]
                good = [p.end for p in book.points if p.end <= cut]
                result = book.candidate(new, 0, matched)
                if not good:
                    self.assertIsNone(result)
                    continue
                (end, kv, f, d), hist = result
                self.assertEqual(end, good[-1])
                self.assertEqual((kv[0], kv[3].end, f[0], d[6]), (end,) * 4)
                self.assertEqual([v.end for v in hist], good)
                self.assertIsNone(book.candidate(new, end, matched))
                self.assertEqual(book.globals[3].end, n)

    def test_shorter_and_growth(self):
        base = list(range(2048))
        b = make(base, slots=2)
        self.assertIsNone(b.candidate(base[:1024], 0, matched))
        different = base[:1024] + [-1] * 65000
        (end, *_), prior = b.candidate(different, 0, matched)
        b = make(different, slots=2, prior=prior, start=end)
        self.assertLessEqual(len(b.points), 2)
        self.assertTrue(all(p.end < len(different) for p in b.points))
        self.assertEqual(b.candidate(different, 0, matched)[0][0], b.points[-1].end)

    def test_extend_then_edit(self):
        base = list(range(16385))
        b = make(base, stride=4096, slots=10)
        extended = base + [-43] * 4700
        self.assertIsNone(b.candidate(extended, len(base), matched))
        prior = b.retained(extended, len(base), matched)
        self.assertEqual([pt.end for pt in prior], [4096, 8192, 12288, 16384])
        extended_book = make(extended, stride=4096, slots=10, prior=prior, start=len(base))
        edit = extended[:10000] + [-24]
        self.assertEqual(extended_book.candidate(edit, 0, matched)[0][0], 8192)
        # A different client may own the best saved state.
        other = base[:5200] + [-42] * 17000
        self.assertEqual([p.end for p in b.retained(other, 16000, matched)], [4096])
        self.assertEqual(b.retained([-24] * 17000, 13000, matched), [])
        self.assertEqual(b.retained(base, 0, matched), [])

    def test_bounds(self):
        for stride, slots in ((0, 5), (1024, 0), (1024, 33), (102400, 5)):
            with self.assertRaises(ValueError):
                Book([], stride, slots)
