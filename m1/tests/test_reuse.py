import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from reuse import CopySource


class TestCopy(unittest.TestCase):
    def test_best_suffix_and_bound(self):
        c = CopySource([1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 10, 11, 12], 3)
        c.accept([1, 2, 3, 4])
        self.assertEqual(c.continuation(2), [5, 6])
        self.assertEqual(c.continuation(2, predicted=[5, 6]), [7, 8])

    def test_prior_output_no_overlap(self):
        c = CopySource([], 5, 3)
        c.accept([1, 2, 3, 4])
        self.assertEqual(c.continuation(32), [])
        c.accept([5, 6, 1, 2, 3])
        self.assertEqual(c.continuation(32), [4, 5, 6])

    def test_matches_are_real_tokens(self):
        rng = random.Random(85)
        for _ in range(400):
            a = [rng.randrange(200101) for _ in range(40)]
            p = rng.randint(0, 31)
            c = CopySource(a, 4)
            c.accept([0] + a[p : p + 4])
            self.assertEqual(c.continuation(5), a[p + 4 : p + 9])

    def test_zero_tokens(self):
        c = CopySource([257, 0, 0, 0, 1, 256], 3)
        c.accept([0, 0, 0])
        self.assertEqual(c.continuation(2), [1, 256])


if __name__ == "__main__":
    unittest.main()
