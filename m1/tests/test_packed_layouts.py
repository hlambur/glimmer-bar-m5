"""Layout changes may reorder the packed words, never their values."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/experiments"))
from packed import shuffle_groups, activation_order


class PackedLayouts(unittest.TestCase):
    def test_narrow_and_broad_projections_use_the_same_packed_weights(self):
        n = 256
        for g in (16, 26, 78):
            original = np.arange(n * g * 32, dtype=np.uint32).reshape(n, g * 32)
            for group in (2, 4):
                new = shuffle_groups(original, g, group).ravel()
                for strips in (4, 8):
                    for tile in range(0, n // 8, strips):
                        for i in range(strips):
                            for layer in (0, 2, g - 1):
                                for b, lane in ((0, 1), (7, 31)):
                                    j = tile + i
                                    off = (
                                        (
                                            ((j // 4 // group * g + layer) * 8 + b) * group
                                            + (j // 4) % group
                                        )
                                        * 32
                                        + lane
                                    ) * 4 + j % 4
                                    self.assertEqual(
                                        new[off],
                                        (((j // 4 * g + layer) * 8 + b) * 32 + lane) * 4 + j % 4,
                                    )

    def test_lane_packed_activations_are_bijective(self):
        perm = activation_order()
        self.assertEqual(sorted(perm), list(range(64)))
        for lane in range(32):
            r = (lane // 16) * 4 + lane // 2 % 4
            c = lane // 8 % 2 * 4 + lane % 2 * 2
            self.assertEqual(perm[2 * lane : 2 * lane + 2], [8 * r + c, 8 * r + c + 1])
