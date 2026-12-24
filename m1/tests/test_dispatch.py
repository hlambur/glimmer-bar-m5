"""Keep fixed-range kernels exclusive to normalized target global attention."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer as g
import global_metal
import mlx.core as mx


class Dispatch(unittest.TestCase):
    def call(self, *, width=47, past=8192, local=False, mask="causal", start=8192):
        q = mx.zeros((1, 32, width, 128), mx.float16)
        k = mx.zeros((1, 2, past + width, 128), mx.float16)
        with (
            patch.object(g, "append_history", return_value=(k, k)),
            patch.object(g, "NORMALIZED_AT", start),
            patch.object(g, "WINDOW_KERNEL", True),
            patch.object(global_metal, "normalized_attention", return_value=q) as fused,
            patch.object(mx.fast, "scaled_dot_product_attention", return_value=q),
            patch.object(g, "masked_attention", return_value=q),
        ):
            out = g.attention(q, k, k, {}, 3, local=local, mask=mask)
            self.assertEqual(out.shape, (width, 4096))
            return fused

    def test_never_use_the_specialized_gain_for_local_or_assistant_heads(self):
        self.call(local=True).assert_not_called()
        self.call(width=8, local=True, past=2000, mask=None).assert_not_called()
        self.call(width=8, past=40, mask=mx.eye(8).astype(mx.bool_)).assert_not_called()

    def test_causal_prompt_and_tree_both_select_normalized(self):
        mask = mx.eye(8).astype(mx.bool_)
        proposal = self.call(width=8, past=258048, mask=mask)
        self.assertIs(proposal.call_args.args[3], mask)
        reader = self.call(width=512, past=129024)
        self.assertIsNone(reader.call_args.args[3])

    def test_explicit_opt_out_and_final_prompt_row_keep_native_path(self):
        self.call(start=-1).assert_not_called()
        self.call(past=258048, width=1).assert_not_called()
