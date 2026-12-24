"""Exercise the global attention candidate near both extreme scores."""

import sys
import unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "runtime"), str(HERE)]
from check_attention import gold
import bounded
import mlx.core as mx


class Bounds(unittest.TestCase):
    def test_all_scores_plus_or_minus_the_bound(self):
        # A uniform row's result equals the mean, independent of the sign of
        # its score. Half the paths exclude the last row of a partial tile.
        for n, parts in [(127, 1), (549, 5), (262143, 64)]:
            q = mx.full((1, 32, 4, 128), 3.87, mx.float16)
            q[:, :, 1::2] = -q[:, :, 1::2]
            k = mx.ones((1, 2, n + 1, 128), mx.float16)
            k[:, 1] = -1
            v = mx.full((1, 2, n + 47, 128), 8.0, mx.float16)
            v[:, :, n - 1] = 61000.0
            tree = mx.eye(4).astype(mx.bool_)
            ref = np.full(q.shape, 8, dtype="f")
            ref[:, :, -1] += (float(np.float16(61000)) - 8) / (n - 3)
            for bk, rows, pad in ((32, 32, 8), (64, 64, 0), (16, 16, 8)):
                with self.subTest(n=n, bk=bk):
                    out = bounded.apply(
                        q, k[:, :, :n], v[:, :, :n], tree, parts=parts, bk=bk, rows=rows, pad=pad
                    )
                    arr = np.asarray(out)
                    self.assertTrue(np.isfinite(arr).all())
                    np.testing.assert_allclose(arr, ref, rtol=0.0006, atol=0.00001)

    def test_extreme_peaks_in_one_partition_and_masked_sibling(self):
        n = 8192
        for w in (3, 8, 19, 43, 56):
            q = np.full((1, 32, w, 128), 3.87, dtype="f2")
            k = np.full((1, 2, n + 16, 128), -1, dtype="f2")
            k[:, :, 79] = 1
            k[:, :, n - 1] = 1
            v = np.zeros_like(k)
            v[:, :, 79] = 3
            v[:, :, n - 1] = 7
            tree = np.eye(w, dtype=bool) if w <= 32 else None
            ref = gold(q, k, v, n, tree)
            self.assertTrue((ref[:, :, :-1] == 3).all() and (ref[:, :, -1] == 5).all())
            for p in (1, 32):
                out = bounded.apply(
                    mx.array(q),
                    mx.array(k)[:, :, :n],
                    mx.array(v)[:, :, :n],
                    None if tree is None else mx.array(tree),
                    parts=p,
                )
                np.testing.assert_array_equal(np.asarray(out), ref)

    def test_head_slices_and_unaligned_suffixes(self):
        for w in (1, 4, 6, 7, 9, 14, 23, 33, 47, 63, 92, 128, 129):
            n = 4096 + w
            rng = np.random.default_rng(w + 728)

            def normal(dims, scale=1.0):
                x = rng.standard_normal(dims, dtype="f")
                return (x * (scale / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5))).astype(
                    "f2"
                )

            q = normal((1, w, 32, 128), 3.87).swapaxes(1, 2)
            k = normal((1, 2, n + 31, 128))
            v = normal((1, 2, n + 52, 128))
            ref = gold(q, k, v, n, None)
            for p in (1, 7, 16):
                with self.subTest(w=w, p=p):
                    out = bounded.apply(
                        mx.array(q.swapaxes(1, 2)).swapaxes(1, 2),
                        mx.array(k)[:, :, :n],
                        mx.array(v)[:, :, :n],
                        None,
                        parts=p,
                    )
                    np.testing.assert_allclose(np.asarray(out), ref, rtol=0.002, atol=0.002)


if __name__ == "__main__":
    unittest.main()
