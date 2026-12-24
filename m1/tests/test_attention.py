"""Independent FP32 checks for shared history and non-causal branch suffixes."""

import sys, unittest
from pathlib import Path
import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from branch_metal import branch_attention


class BranchAttention(unittest.TestCase):
    def test_nearly_full_globals_with_different_values_for_each_head(self):
        # A uniform softmax has a closed-form answer. Put distinctive rows
        # above the 16-bit index range and in a partially masked last tile.
        n, w = 262143, 6
        k = mx.zeros((1, 2, n + 1, 128), dtype=mx.float16)
        v = mx.zeros_like(k)
        q = mx.zeros((1, 32, w, 128), dtype=mx.float16)
        v[0, 0, 145803] = 32768
        v[0, 1, 257043] = -32768
        v[0, :, n - 1] = 16384
        tree = mx.eye(w, dtype=mx.float32).astype(mx.bool_)
        out = branch_attention(q, k[:, :, :n], v[:, :, :n], tree, parts=64)
        expect = np.full(out.shape, 32768 / (n - w + 1))
        expect[:, 16:] *= -1
        expect[:, :, -1] += 16384 / (n - w + 1)
        np.testing.assert_allclose(np.asarray(out), expect, rtol=0.0005, atol=0.00004)

    def test_arbitrary_tree_and_padded_kv_views(self):
        rng = np.random.default_rng(921)
        for n, w in [(64, 8), (73, 5), (501, 16), (113, 32), (4133, 8)]:
            with self.subTest(n=n, width=w):
                q = (rng.normal(size=(1, 32, w, 128)) * 2.5).astype(np.float16)
                k = rng.normal(size=(1, 2, n + 37, 128)).astype(np.float16)
                v = rng.normal(size=(1, 2, n + 69, 128)).astype(np.float16)
                tree = np.eye(w, dtype=bool)
                for i in range(1, w):
                    tree[i] |= tree[(i - 1) // 2]
                mask = np.ones((w, n), dtype=bool)
                mask[:, -w:] = tree
                out = branch_attention(
                    mx.array(q), mx.array(k)[:, :, :n], mx.array(v)[:, :, :n], mx.array(tree), parts=23
                )
                scores = q.astype("f").reshape(2, 16 * w, 128) @ k[0, :, :n].astype("f").transpose(
                    0, 2, 1
                )
                scores = scores.reshape(2, 16, w, n) * 128**-0.5
                scores = np.where(mask, scores, -np.inf)
                weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
                weights /= weights.sum(axis=-1, keepdims=True)
                ref = (weights.reshape(2, 16 * w, n) @ v[0, :, :n].astype("f")).reshape(q.shape)
                np.testing.assert_allclose(np.asarray(out), ref, atol=0.002, rtol=0.002)

    def test_an_unseen_sibling_cannot_change_previous_query(self):
        n, w = 137, 8
        q = mx.ones((1, 32, w, 128), dtype=mx.float16)
        k = mx.zeros((1, 2, n, 128), dtype=mx.float16)
        v = mx.zeros_like(k)
        v[:, :, -1, :] = 1000
        tree = mx.eye(w, dtype=mx.float32).astype(mx.bool_)
        out = branch_attention(q, k, v, tree, parts=5)
        self.assertEqual(mx.max(mx.abs(out[:, :, :-1])).item(), 0)
        self.assertAlmostEqual(
            mx.mean(out[:, :, -1, :].astype(mx.float32)).item(), 1000 / 130, delta=0.005
        )
