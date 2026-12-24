"""Check the local target rotation, exact window and speculative branches."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer as g
import global_metal as glob


class Windowed(unittest.TestCase):
    def test_draft_and_unconfigured_callers_are_isolated(self):
        w, n = 8, 2055
        q = mx.zeros((1, 32, w, 128), mx.float16)
        k = mx.zeros((1, 2, n, 128), mx.float16)
        tree = mx.ones((w, n), mx.bool_)
        with (
            patch.object(g, "append_history", return_value=(k, k)),
            patch.object(g, "TARGET_WINDOW", True),
            patch.object(glob, "normalized_attention", return_value=q) as specialized,
            patch.object(g, "masked_attention", return_value=q),
            patch.object(mx.fast, "scaled_dot_product_attention", return_value=q),
        ):
            g.attention(q, k, k, {}, 0, local=True, mask=tree)
            g.attention(q, k, k, {}, 0, local=True, mask=None)
            specialized.assert_not_called()
            g.attention(q, k, k, {}, 0, local=True, mask=tree, target_window=True)
            self.assertEqual(specialized.call_args.kwargs["window"], 2048)
            self.assertIs(specialized.call_args.args[3], tree)

    def test_every_depth_has_its_own_left_and_right_cutoff(self):
        for w in [1, 4, 7, 8, 13, 32, 47, 64, 128, 512]:
            n = 2047 + w
            q = mx.full((1, 32, w, 128), 3.87, mx.float16)
            k = mx.full((1, 2, n + 3, 128), -1, mx.float16)
            v = mx.zeros((1, 2, n + 7, 128), mx.float16)
            # A marker dropping out on every query, another entering in order.
            v[:, :, :w] = 2048
            v[:, :, n - w : n] = 4096
            for parts in (1, 4):
                got = glob.normalized_attention(
                    q, k[:, :, :n], v[:, :, :n], None, window=2048, parts=parts
                )
                ref = np.broadcast_to((np.arange(w) + w + 2)[None, None, :, None], q.shape)
                np.testing.assert_allclose(np.asarray(got), ref, atol=0.01)

    def test_local_tree_excludes_sibling_and_respects_each_depth(self):
        for past, w in [(136, 4), (2035, 8), (2047, 6), (2047, 8)]:
            n = past + w
            paths = [[0]]
            for r in range(1, w):
                paths.append(paths[(r - 1) // 2] + [r])
            keep = np.zeros((w, n), bool)
            for r, path in enumerate(paths):
                keep[r, max(0, past + len(path) - 2048) : past] = True
                keep[r, np.array(path) + past] = True
            mx.random.seed(past + w)
            pos = mx.array([260000 + len(p) - 1 for p in paths])
            q = g.rope(g.norm(mx.random.normal((1, 32, w, 128))) * 3.87, pos).astype(mx.float16)
            k = g.rope(g.norm(mx.random.normal((1, 2, n, 128))), 260000 - past).astype(mx.float16)
            v = mx.random.normal(k.shape).astype(mx.float16)
            kf, vf = np.asarray(k).astype("f"), np.asarray(v).astype("f")
            qf = np.asarray(q).astype("f").reshape(2, 16 * w, 128)
            self.assertLess(np.linalg.norm(qf, axis=-1).max(), 44.0)
            self.assertLess(np.linalg.norm(kf, axis=-1).max(), 11.33)
            dots = (qf @ kf[0].swapaxes(-1, -2)).reshape(2, 16, w, n) * 128**-0.5
            dots = np.where(keep, dots, -np.inf)
            p = np.exp(dots - dots.max(-1, keepdims=True))
            ref = ((p / p.sum(-1, keepdims=True)).reshape(2, 16 * w, n) @ vf[0]).reshape(q.shape)
            for parts in [1, 2, 4]:
                out = glob.normalized_attention(q, k, v, mx.array(keep), window=2048, parts=parts)
                np.testing.assert_allclose(np.asarray(out), ref, rtol=0.002, atol=0.002)
