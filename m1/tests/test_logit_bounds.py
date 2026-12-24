"""Absolute magnitudes for the QK-normalized, ungained full attention heads."""

import math
import unittest
import numpy as np


class NormalizedHead(unittest.TestCase):
    def test_direct_float32_exponentials_fit_at_full_range(self):
        # Dot of QK-normalized 128-channel vectors, scaled by 1/sqrt(128).
        # Allow 1% extra head norm on *each* input for FP16 conversion.
        worst = 3.87 * math.sqrt(128) * 1.01**2
        self.assertLess(worst, 45)
        self.assertGreater(math.exp(-45), np.finfo(np.float32).tiny)
        self.assertLess(
            1048576 * math.exp(45) * float(np.finfo(np.float16).max), np.finfo(np.float32).max
        )

    def test_emulated_reduction_near_both_limits_and_empty_last_partition(self):
        rng = np.random.default_rng(916)
        logits = rng.uniform(-45, 45, (8, 8192)).astype("f")
        logits[0, :] = -45
        logits[1, :] = 45
        logits[2, :] = -45
        logits[2, 7777] = 45
        logits[3:, :1024] = -np.inf
        logits[:, 8064:] = -np.inf
        v = rng.uniform(-60000, 60000, (8192, 16)).astype("f2").astype("f")
        direct = np.exp2(logits * np.float32(math.log2(math.e))).reshape(-1, 64, 128)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            partial = np.einsum("wpk,pkd->wpd", direct, v.reshape(64, 128, 16))
            y = partial.sum(axis=1) / direct.sum(axis=(1, 2))[:, None]
        stable = np.exp((logits - logits.max(axis=-1, keepdims=True)).astype("d"))
        expected = stable @ v / stable.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(y, expected, rtol=0.00015, atol=0.15)
