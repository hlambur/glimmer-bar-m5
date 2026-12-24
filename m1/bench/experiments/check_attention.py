"""Independent numerical checks for the M1 attention scheduling experiments."""

import sys
import unittest
from pathlib import Path
import numpy as np

MODES = (
    "fixed",
    "fixed0",
    "lane",
    "plain",
    "vector",
    "strip",
    "shared",
    "pack",
    "dual",
    "stream",
    "dualstream",
    "normpack",
    "normdual",
    "normstream",
    "normdualstream",
)


def data(n, w, seed):
    rng = np.random.default_rng(seed)
    q = (rng.normal(size=(1, 32, w, 128)) * 3.87).astype(np.float16)
    k = rng.normal(size=(1, 2, n + 21, 128)).astype(np.float16)
    v = rng.normal(size=(1, 2, n + 57, 128)).astype(np.float16)
    tree = np.eye(w, dtype=bool)
    for i in range(1, w):
        tree[i] |= tree[(i - 1) // 2]
    return q, k, v, tree


def gold(q, k, v, n, tree):
    # Independent dense evaluation, including noncontiguous rows of a partially filled cache.
    w = q.shape[2]
    scores = q.astype("f").reshape(2, 16 * w, 128) @ k[0, :, :n].astype("f").transpose(0, 2, 1)
    scores = scores.reshape(2, 16, w, n) * 128**-0.5
    mask = np.ones((w, n), bool)
    mask[:, -w:] = np.tri(w, dtype=bool) if tree is None else tree
    scores = np.where(mask, scores, -np.inf)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return (probs.reshape(2, 16 * w, n) @ v[0, :, :n].astype("f")).reshape(q.shape)


class TiledAttention(unittest.TestCase):
    def test_split_and_unsplit(self):
        from qkv import run
        import mlx.core as mx

        for n, w in [(17, 9), (32, 8), (73, 5), (99, 32), (273, 128), (541, 512), (8211, 6)]:
            q, k, v, tree = data(n, w, 87 + n)
            arrays = mx.array(q), mx.array(k)[:, :, :n], mx.array(v)[:, :, :n]
            for causal in (True, False):
                if not causal and w > 32:
                    continue
                ref = gold(q, k, v, n, None if causal else tree)
                mask = None if causal else mx.array(tree)
                for mode in MODES:
                    for rows, bk, parts in ((32, 32, 3), (16, 16, 1), (64, 64, 5)):
                        if mode in ("shared", "fixed") and bk == 64:
                            continue
                        with self.subTest(keys=n, width=w, tile=bk, mode=mode, causal=causal):
                            out = run(*arrays, mask, mode, rows, bk, parts)
                            np.testing.assert_allclose(np.asarray(out), ref, rtol=0.002, atol=0.002)

    def test_partial_row_groups_and_uneven_history_splits(self):
        from qkv import run
        import mlx.core as mx

        for n, w in ((143, 6), (541, 39), (1028, 128)):
            q, k, v, tree = data(n, w, 8739 + n)
            boolean = tree if w <= 32 else None
            ref = gold(q, k, v, n, boolean)
            for rows in (48, 64, 96, 128):
                for mode in ("shared", "shared4", "shared5"):
                    with self.subTest(rows=rows, mode=mode, width=w):
                        out = run(
                            mx.array(q),
                            mx.array(k)[:, :, :n],
                            mx.array(v)[:, :, :n],
                            mx.array(tree) if boolean is not None else None,
                            mode,
                            rows,
                            32,
                            7,
                        )
                        np.testing.assert_allclose(np.asarray(out), ref, rtol=0.002, atol=0.002)

    def test_one_active_token_per_row_above_64k(self):
        from qkv import run
        import mlx.core as mx

        n, w = 262143, 6
        q = mx.zeros((1, 32, w, 128), mx.float16)
        k = mx.zeros((1, 2, n + 1, 128), mx.float16)
        v = mx.zeros_like(k)
        v[0, 0, 145803] = 32768
        v[0, 1, 257043] = -32768
        v[0, :, n - 1] = 16384
        mask = mx.eye(w).astype(mx.bool_)
        ref = np.full(q.shape, 32768 / (n - w + 1))
        ref[:, 16:] *= -1
        ref[:, :, -1] += 16384 / (n - w + 1)
        for mode in MODES:
            out = run(q, k[:, :, :n], v[:, :, :n], mask, mode, 32, 32, 64)
            np.testing.assert_allclose(np.asarray(out), ref, rtol=0.0005, atol=0.00004)

    def test_masked_sibling_and_full_empty_segments(self):
        from qkv import run
        import mlx.core as mx

        n, w = 33, 32
        q = mx.ones((1, 32, w, 128), mx.float16)
        k = mx.zeros((1, 2, n, 128), mx.float16)
        v = mx.zeros_like(k)
        v[:, :, -1, :] = 1000
        tree = mx.eye(w).astype(mx.bool_)
        for mode in MODES:
            out = run(q, k, v, tree, mode, 16, 16, 3)
            self.assertEqual(mx.max(mx.abs(out[:, :, :-1])).item(), 0)
            self.assertEqual(mx.min(out[:, :, -1]).item(), 500)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    unittest.main()
