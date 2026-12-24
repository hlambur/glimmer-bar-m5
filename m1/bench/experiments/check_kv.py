"""Verify the key transpose and value lane layout by reading every packed element."""

import unittest
import numpy as np


class KeyValuePacking(unittest.TestCase):
    def test_padded_two_head_arrays(self):
        from kv_packing import prepare
        import mlx.core as mx

        for n in (1, 8, 16, 73, 257):
            rng = np.random.default_rng(303 + n)
            source = [rng.standard_normal((1, 2, n + 9, 128)).astype("f2") for _ in range(2)]
            inputs = [mx.array(x)[:, :, :n] for x in source]
            k, v = prepare(*inputs)
            for a, p, transpose in zip(source, (k, v), (True, False)):
                ref = np.pad(a[:, :, :n], ((0, 0), (0, 0), (0, (-n) % 64), (0, 0)))
                tile = ref.reshape(2, -1, 8, 16, 8).transpose(0, 1, 3, 2, 4)
                if transpose:
                    tile = tile.swapaxes(-2, -1)
                actual = np.asarray(p).reshape(2, -1, 16, 32, 2)
                for lane in range(32):
                    r = lane // 16 * 4 + lane // 2 % 4
                    c = lane // 8 % 2 * 4 + lane % 2 * 2
                    np.testing.assert_array_equal(actual[:, :, :, lane], tile[:, :, :, r, c : c + 2])


if __name__ == "__main__":
    unittest.main()
