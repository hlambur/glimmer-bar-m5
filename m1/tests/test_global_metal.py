"""Numerical and causal isolation checks for normalized global attention."""

import itertools
from pathlib import Path
import sys
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from global_metal import normalized_attention, schedule


class Normalized(unittest.TestCase):
    def test_full_context_with_opposite_extreme_scores_and_partial_last_tile(self):
        for width, rows in ((4, 64), (6, 32), (8, 64)):
            n = 262143
            q = mx.full((1, 32, width, 128), 3.87, mx.float16)
            k = mx.full((1, 2, n + 5, 128), -1, mx.float16)
            k[:, 1] = 1
            v = mx.full((1, 2, n + 17, 128), 8, mx.float16)
            v[:, :, n - 1] = 61000
            tree = mx.eye(width).astype(mx.bool_)
            out = normalized_attention(q, k[:, :, :n], v[:, :, :n], tree, parts=64, rows=rows)
            ref = np.full(q.shape, 8, dtype="f")
            ref[:, :, -1] += (float(np.float16(61000)) - 8) / (n - width + 1)
            self.assertTrue(np.isfinite(np.asarray(out)).all())
            np.testing.assert_allclose(np.asarray(out), ref, rtol=0.0006, atol=0.00001)

    def test_mixed_suffixes_with_independent_dense_reference(self):
        for w in (1, 3, 4, 5, 6, 8, 17, 32, 47, 64, 128, 512):
            n = 513 + w
            rng = np.random.default_rng(47 + w)

            def normal(shape, gain=1):
                t = rng.standard_normal(shape, dtype="f")
                return (t * (gain / np.sqrt((t * t).mean(-1, keepdims=True) + 1e-5))).astype("f2")

            q = normal((1, w, 32, 128), 3.87).swapaxes(1, 2)
            k = normal((1, 2, n + 45, 128))
            v = rng.standard_normal((1, 2, n + 63, 128), dtype="f").astype("f2")
            qs = mx.array(q.swapaxes(1, 2)).swapaxes(1, 2)
            arrays = qs, mx.array(k)[:, :, :n], mx.array(v)[:, :, :n]
            tree = np.eye(w, dtype=bool)
            for i in range(1, w):
                tree[i] |= tree[(i - 1) // 2]
            for causal, parts in itertools.product(([True, False] if w <= 32 else [True]), (1, 7)):
                with self.subTest(width=w, causal=causal, parts=parts):
                    # The test covers partially empty partitions, head-boundary
                    # crossings and strided K and V views with different lengths.
                    mask = np.ones((w, n), bool)
                    mask[:, -w:] = np.tri(w, dtype=bool) if causal else tree
                    scores = q.astype("f").reshape(2, 16 * w, 128) @ k[0, :, :n].astype("f").swapaxes(
                        -1, -2
                    )
                    scores = np.where(mask, scores.reshape(2, 16, w, n) * 128**-0.5, -np.inf)
                    prob = np.exp(scores - scores.max(-1, keepdims=True))
                    prob /= prob.sum(-1, keepdims=True)
                    ref = (prob.reshape(2, 16 * w, n) @ v[0, :, :n].astype("f")).reshape(q.shape)
                    out = normalized_attention(
                        *arrays,
                        None if causal else mx.array(tree),
                        parts=parts,
                        rows=32 if w % 4 and w < 16 else 64,
                    )
                    np.testing.assert_allclose(np.asarray(out), ref, atol=0.002, rtol=0.002)

    def test_late_dominant_key_is_only_visible_in_its_own_branch(self):
        n, w = 8193, 8
        q = mx.full((1, 32, w, 128), 3.87, mx.float16)
        k = mx.full((1, 2, n, 128), -1, mx.float16)
        k[:, :, 143] = 1
        k[:, :, -1] = 1
        v = mx.zeros_like(k)
        v[:, :, 143] = 3
        v[:, :, -1] = 7
        tree = mx.eye(w).astype(mx.bool_)
        for mask in (None, tree):
            out = normalized_attention(q, k, v, mask, parts=64, rows=64)
            ref = np.full(q.shape, 3, dtype="f")
            ref[:, :, -1] = 5
            np.testing.assert_array_equal(np.asarray(out), ref)

    def test_schedule_is_bounded_and_does_not_depend_on_prompt_contents(self):
        for past in (8192, 32768, 65536, 131072, 258048):
            for width in (1, 2, 3, 4, 6, 8, 22, 43, 56, 127, 512, 1024, 2048):
                rows, parts = schedule(past, width)
                self.assertIn(rows, (32, 64))
                self.assertTrue(1 <= parts <= 256)
                self.assertLessEqual(4 * 128 * 32 * width * parts, 64 << 20)
