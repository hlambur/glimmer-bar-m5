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

    def test_repeated_boilerplate_does_not_hide_the_unique_module(self):
        block = [101, 102, 103, 104, 105, 106]
        text = [t for i in range(400) for t in [30000 + i, *block, 90000 + i]]
        c = CopySource(text, 6)
        c.accept([0, 30029, *block])
        self.assertEqual(c.continuation(1), [90029])

    def test_verified_copy_keeps_alignment_past_a_long_identical_span(self):
        body = list(range(120, 201))
        text = [32, *body, 100, 85, *body, 555]
        c = CopySource(text, 6)
        c.accept([32, *body[:12]])
        self.assertEqual(c.continuation(68), body[12:-1])
        # The last token in the block is the extra prediction that follows
        # a completely accepted match.
        c.accept(body[12:])
        self.assertEqual(c.continuation(2), [100, 85])

    def test_one_divergent_token_breaks_copy_alignment(self):
        body = list(range(120, 201))
        c = CopySource([32, *body, 100, 85, *body, 555], 6)
        c.accept([32, *body[:12]])
        c.continuation(68)
        c.accept([992, *body[13:]])
        self.assertEqual(c.continuation(2), [555])

    def test_longest_suffix_against_exhaustive_matching(self):
        rng = random.Random(341)
        for _ in range(220):
            source = [rng.choice([0, 1, 256, 65536]) for _ in range(220)]
            query = [rng.choice([0, 1, 256, 65536]) for _ in range(19)]
            c = CopySource(source, 2)
            c.accept(query)
            possible = [
                (n, j)
                for j in range(2, len(source))
                for n in range(2, min(j, len(query)) + 1)
                if query[-n:] == source[j - n : j]
            ]
            best = max(possible, default=(0, None))[1]
            expected = [] if best is None else source[best : best + 11]
            self.assertEqual(c.continuation(11), expected)


class EditResume(unittest.TestCase):
    def example(self, new, *, mode=1, old=(14, 15)):
        text = [*range(1, 14), *old, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
        c = CopySource(text, 6, realign=mode)
        c.accept(list(range(1, 9)))
        self.assertEqual(c.continuation(10)[:5], [9, 10, 11, 12, 13])
        c.accept([9, 10, 11, 12, 13, new[0] if new else 20])
        self.assertIsNone(c.cursor)
        return c

    def test_rejoin_after_verified_insertion_deletion_or_replacement(self):
        for new, old in (([400], [14]), ([610, 611], []), ([], [14, 15]), ([99], [14, 15])):
            c = self.example(new, old=old)
            wanted = ([*new, 20, 21, 22])[1:]
            self.assertEqual(c.continuation(3, wanted), [23, 24, 25])
            self.assertIsNone(c.cursor)
            c.accept(wanted)
            self.assertEqual(c.continuation(4), [23, 24, 25, 26])

    def test_short_or_ambiguous_evidence_never_moves_the_cursor(self):
        c = self.example([503])
        self.assertEqual(c.continuation(2, [20, 21]), [])
        c.accept([73] * 43)
        self.assertEqual(c.continuation(3, [20, 21, 22]), [])
        c = CopySource(list(range(18)) + [3, 4, 5, 6, 7, 3, 4, 5, 123], 6, realign=1)
        c.accept(list(range(13)))
        c.continuation(3)
        c.accept([111])
        self.assertEqual(c.continuation(3, [3, 4, 5]), [])

    def test_verified_repeated_change_only_affects_proposals(self):
        text = list(range(1, 16)) + [41, 42, 43, 44, 45, 46, 15, 59]
        c = CopySource(text, 6, realign=2)
        c.accept(list(range(1, 10)))
        self.assertEqual(c.continuation(6), list(range(10, 16)))
        c.accept([10, 11, 12, 13, 14, 111])
        # A draft alone may never teach a substitution.
        c.continuation(5, [41, 42, 43])
        self.assertIsNone(c.change)
        c.accept([41, 42, 43])
        self.assertEqual(c.continuation(5), [44, 45, 46, 111, 59])
        self.assertEqual(c.source, text)
        self.assertEqual(c.output, [*range(1, 15), 111, 41, 42, 43])
        c.accept([44, 45, 46, 15])
        self.assertIsNone(c.change)
        self.assertEqual(c.continuation(5), [59])

    def test_edit_learning_does_not_depend_on_decode_chunk_boundaries(self):
        source = [*range(1, 70), 15, 777]
        for step in (1, 3, 5, 8, 16, 32, 64):
            c = CopySource(source, 6, realign=2)
            c.accept(list(range(1, 10)))
            c.continuation(6)
            verified = [10, 11, 12, 13, 14, 111, *range(16, 68)]
            c.accept(verified[:6])
            for j in range(6, len(verified), step):
                c.accept(verified[j : j + step])
            self.assertEqual(c.continuation(4), [68, 69, 111, 777], step)

    def test_rejected_early_guess_does_not_claim_a_copied_span(self):
        c = CopySource(list(range(50)), 6, realign=2)
        c.accept([19, 1])
        self.assertEqual(c.continuation(2, [2, 3, 4, 5, 6]), [7, 8])
        c.accept([111])
        self.assertIsNone(c.cursor)
        self.assertFalse(c.edit)


if __name__ == "__main__":
    unittest.main()
