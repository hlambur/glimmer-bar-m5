"""Check M1 projection packing, rectangular tiles and rounding against direct FP32 math."""

from pathlib import Path
import sys, unittest
import numpy as np
import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import metal


class Projection(unittest.TestCase):
    def test_middle_chunks_match_the_full_final_projection_bit_for_bit(self):
        import glimmer as g

        mx.random.seed(65536)
        n, k = 8704, 6656
        p = mx.random.randint(0, 256, (n, k // 2), dtype=mx.uint8)
        s = mx.random.uniform(0.0005, 0.003, (n, k // 256)).astype(mx.float16)
        o = mx.random.uniform(-10, -5, (n, k // 256)).astype(mx.float16)
        w = metal.pack(p, s, o)
        scale = mx.random.uniform(0.8, 1.2, (k,))
        for m in (8, 128, 512):
            x = mx.random.normal((m, k))
            _, k1, v1, _ = g.heads_in(x, scale, w)
            k2, v2 = g.final_kv(x, scale, w)
            np.testing.assert_array_equal(np.asarray(k1), np.asarray(k2))
            np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))

    def test_split_and_group_scales(self):
        rng = np.random.default_rng(171)
        for m, k, n, draft in [
            (1, 6656, 64, False),
            (8, 19968, 128, False),
            (7, 4096, 128, False),
            (8, 6656, 256, True),
            (16, 4096, 128, False),
            (32, 6656, 64, False),
            (129, 1024, 64, False),
        ]:
            with self.subTest(rows=m, channels=k):
                x = rng.normal(size=(m, k)).astype("f")
                p = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
                s = rng.uniform(0.001, 0.02, (n, k // 256)).astype("e")
                o = rng.uniform(-11, -5, (n, k // 256)).astype("e")
                w = metal.pack(mx.array(p), mx.array(s), mx.array(o))
                out = metal.linear(mx.array(x), w, draft=draft)
                codes = np.stack([p & 15, p >> 4], axis=-1).reshape(n, -1, 256).astype("f")
                mat = ((codes + o[:, :, None]) * s[:, :, None]).reshape(n, k)
                if draft:
                    a = x.astype("e").astype("f")
                else:
                    scales = (np.abs(x).max(1, keepdims=True) / 127).astype("e").astype("f")
                    a = np.clip(np.rint(x / scales), -127, 127) * scales
                ref = a @ mat.T
                np.testing.assert_allclose(np.array(out), ref, atol=0.0002, rtol=0.0002)

    def test_tail_and_pair_tiles(self):
        for rows, tiles in [
            (8, 1),
            (16, 1),
            (24, 3),
            (32, 4),
            (40, 1),
            (48, 3),
            (56, 1),
            (64, 4),
            (128, 4),
            (512, 4),
        ]:
            self.assertEqual(metal.target_tiles(rows), tiles)
        for m in (16, 34, 55):
            k, n = 1024, 128
            p = mx.random.randint(0, 256, (n, k // 2), dtype=mx.uint8)
            s = mx.full((n, k // 256), 0.001, mx.float16)
            o = mx.full((n, k // 256), -6, mx.float16)
            weights = metal.pack(p, s, o)
            x = mx.random.normal((m, k))
            # A row's activation quantizer and accumulations should match
            # the same row inside an ordinary 32-row tile.
            reference = metal.linear(mx.pad(x, [(0, 64 - m), (0, 0)]), weights)[:m]
            np.testing.assert_array_equal(np.asarray(metal.linear(x, weights)), np.asarray(reference))
