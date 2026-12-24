from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer as g
import mlx.core as mx
import numpy as np


class AssistantSchedule(unittest.TestCase):
    def test_uncompiled_and_compiled_context_paths(self):
        mx.random.seed(231)
        d = 64
        conv = {
            "base_kernel": mx.random.normal((2, 2, d)).astype(mx.float16),
            "kernel_projection": mx.random.normal((4 * d // 16, d)).astype(mx.float16),
        }
        for w in (4, 8, 16):
            inputs = mx.random.normal((w, d))
            value, vector = g.conv_input(inputs, conv)
            actual, other = g.compiled_conv_input(inputs, conv)
            np.testing.assert_allclose(np.array(actual), np.array(value), atol=0.02, rtol=0.0001)
            np.testing.assert_allclose(np.array(other), np.array(vector), atol=0.02, rtol=0.0001)
            direct = g.convolve(inputs, vector)
            compiled = g.compiled_convolve(inputs, other)
            np.testing.assert_allclose(np.array(compiled), np.array(direct), atol=0.02, rtol=0.0001)
