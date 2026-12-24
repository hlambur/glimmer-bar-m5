from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/experiments"))
import policy_replay as replay
from proposals import expected


class Replay(unittest.TestCase):
    def test_live_target_path_defines_the_next_visited_proposal(self):
        steps = np.array([3, 1, 1, 3, 1, 1, 1])
        work = np.array([4.0, 100, 100, 2.0, 100, 100, 1.0])
        self.assertAlmostEqual(replay.path_cost(steps, work, starts=1), 1)
        self.assertEqual(replay.path_cost(np.ones(7, dtype=int), work, starts=1), 407 / 7)
        with self.assertRaises(ValueError):
            replay.path_cost(np.array([1, 0]), work[:2])

    def test_batched_expansion_matches_the_independent_heap(self):
        rng = np.random.default_rng(4927)
        top = np.tile(np.arange(16), (40, 7, 1))
        tokens = rng.integers(0, 16, 40)
        scores = rng.normal(0, 1.5, (40, 7, 16, 16)).astype("f")
        # Make the exact continuation probable at variable depths.
        for i in range(33):
            for j in range(i % 7):
                scores[i, j, :, tokens[i + j + 1]] += 9
        ref_count, ref_mass = expected(tokens.tolist(), top.tolist(), scores, 1.5, 1.5, 1.0)
        windows = np.lib.stride_tricks.sliding_window_view(tokens, 8)[:, 1:]
        count, mass, chains = replay.expand(windows, top[:-7], scores[:-7], 1.5, 1.0)
        np.testing.assert_array_equal(count, ref_count[:-7])
        np.testing.assert_allclose(mass, ref_mass[:-7], atol=1e-5)
        self.assertTrue(chains[:, :2].all())
        self.assertTrue(np.all(~chains[:, 2:] | chains[:, 1:-1]))
        self.assertTrue((chains[:, -1] == False).any())

    def test_width_penalty_only_affects_the_decision_at_its_own_width(self):
        table = replay.estimated(258048, [4, 6, 8], 39, 6)
        shifted = replay.estimated(258048, [4, 6, 8], 39, 7)
        np.testing.assert_allclose(table, [100 + 39 * 258048 / 1e6 * w for w in (4, 6, 8)])
        np.testing.assert_array_equal(shifted[[0, 2]], table[[0, 2]])
        self.assertGreater(shifted[1], table[1])
