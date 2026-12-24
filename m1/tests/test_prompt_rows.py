"""Check row counts at every layer of a small synthetic model."""

from pathlib import Path
import sys
from unittest.mock import patch
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer as g


class PromptOutput(unittest.TestCase):
    def run_target(self, width, paths=None, *, need_logits=True):
        original = mx.default_device()
        self.addCleanup(mx.set_default_device, original)
        mx.set_default_device(mx.cpu)
        calls = []

        def heads(x, *_):
            q = x[None, None]
            return q, q, x, x

        def read(q, k, v, cache, i, local, mask, *, target_window):
            self.assertEqual(target_window, local)
            calls.append((q.shape[2], k.shape[2], len(v), local, type(mask)))
            return q[0, 0]

        def store(k, v, cache, i, local):
            calls.append((0, k.shape[2], len(v), local, None))

        def out(x, y, gate, *_):
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(x.shape, gate.shape)
            return x

        layer = dict.fromkeys(
            "input_layernorm qkvg o post_attention_layernorm pre_feedforward_layernorm ff down post_feedforward_layernorm".split()
        )
        weights = {"layers": [layer] * 52, "head": None, "norm": None}
        with patch.multiple(
            g,
            COMPILE_LAYERS=True,
            BRANCH_AT=8192,
            heads_in=heads,
            attention=read,
            append_history=store,
            final_kv=lambda x, *_: (x[None, None], x),
            block_out=out,
            rope=lambda x, pos: x,
            embed=lambda w, ids: ids[:, None],
            norm=lambda x, *_: x,
            linear=lambda x, w: x,
        ):
            logits, features = g.target(
                weights, mx.arange(width), {}, 129024, paths, need_logits=need_logits
            )
        self.assertEqual(features.shape, (width, 5))
        self.assertTrue(all(c[0:3] == (width,) * 3 for c in calls[:-1]))
        self.assertEqual(len(calls), 52)
        return calls[-1], None if logits is None else logits.flatten().tolist()

    def test_intermediate_piece_produces_all_kv_and_no_last_queries(self):
        last, logits = self.run_target(512, need_logits=False)
        self.assertEqual(last, (0, 512, 512, False, None))
        self.assertIsNone(logits)

    def test_last_global_reads_each_key_but_only_predicts_one_prompt_row(self):
        for width in (1, 4, 13, 32, 47, 128, 512):
            with self.subTest(width=width):
                last, output = self.run_target(width)
                self.assertEqual(last, (1, width, width, False, str))
                self.assertEqual(output, [width - 1])

    def test_generation_requires_each_proposed_row(self):
        for paths in (g.COPY_PATHS[:16], [[0], [0, 1], [0, 2], [0, 2, 3]]):
            width = len(paths)
            last, output = self.run_target(width, paths)
            self.assertEqual(last, (width, width, width, False, mx.array))
            self.assertEqual(output, list(range(width)))
