"""Cancellation, exact capacity, and retry without allocating real weights."""

import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer as g


class Prefill(unittest.TestCase):
    def setUp(self):
        default = mx.default_device()
        self.addCleanup(mx.set_default_device, default)
        mx.set_default_device(mx.cpu)
        self.reads = []
        self.buffered = False
        self.settings = patch.multiple(
            g,
            PREFILL=128,
            CONTEXT=1024,
            WINDOW=64,
            ARCHIVE_AT=128,
            EDIT_TAIL=0,
            ARCHIVE_KIND="file",
            COPY_MIN=0,
            propose=self.propose,
        )
        self.settings.start()
        self.enterContext(patch.object(g, "target", self.target))
        self.addCleanup(self.settings.stop)
        self.prefix = {}

    def tearDown(self):
        archive = self.prefix.get("archive")
        if archive and archive.file:
            archive.file.close()

    def target(self, weights, ids, cache, pos, paths=None):
        self.reads.append((pos, len(ids)))
        if paths:
            self.assertEqual(len(paths), len(ids))
        values = ids.astype(mx.float16).reshape(1, 1, -1, 1)
        for layer in [0, 3]:
            if self.buffered and layer == 3:
                cache[layer] = g.extend(cache.get(layer), (values, values), 128)
                continue
            rows = values
            if layer in cache:
                rows = mx.concatenate([cache[layer][0], values], axis=2)
            cache[layer] = rows, rows
        logits = mx.zeros((1 if paths is None else len(ids), 3))
        return logits, values.reshape(len(ids), 1)

    def propose(self, *args):
        return [0] * 8, g.COPY_PATHS[:8]

    def check_branch(self, tokens, reuse):
        self.reads.clear()
        list(g.generate(None, None, tokens, prefix=self.prefix, limit=1))
        self.assertEqual(self.prefix["reused"], reuse)
        self.assertEqual(self.reads[0][0], reuse)
        anchor = self.prefix["entries"][0][0]
        self.assertEqual(anchor[1][0][0].flatten().tolist(), tokens[-63:])
        pair = anchor[1][3].view() if self.buffered else anchor[1][3]
        self.assertEqual(pair[0].flatten().tolist(), tokens)
        self.assertEqual(anchor[2][0].flatten().tolist(), tokens[-63:])

    def test_return_to_earlier_question_after_many_similar_queries(self):
        # Each new query shares more than the original snapshot. This used
        # to push the earliest editable point forward on every branch.
        base = list(range(600))
        with patch.multiple(g, PREFILL=32, EDIT_TAIL=63):
            self.check_branch(base + [33] * 16, 0)
            for i in range(8):
                self.check_branch(base + [33] * 8 + [80 + i] * 16, 608)
            self.check_branch(base + [90] * 40, 600)
            self.check_branch(base + [90] * 40, 639)
            self.check_branch(base[:580] + [31] * 45, 580)

    def test_window_can_slide_when_a_later_question_grows(self):
        base = list(range(600))
        with patch.multiple(g, PREFILL=32, EDIT_TAIL=63):
            self.check_branch(base + [33] * 16, 0)
            self.check_branch(base + [35] * 57, 600)
            self.check_branch(base[:594] + [39] * 48, 594)
            self.check_branch(base[:419] + [41] * 93, 419)

    def test_switch_back_after_a_question_moves_the_window(self):
        self.buffered = True
        base = list(range(600))
        with patch.multiple(g, PREFILL=32, EDIT_TAIL=63):
            self.check_branch(base + [33] * 16, 0)
            self.check_branch(base + [35] * 57, 600)
            self.check_branch(base[:580] + [39] * 48, 580)
            self.check_branch(base[:580] + [31] * 37, 580)

    def test_keep_earlier_source_when_two_followups_extend_the_prompt(self):
        self.buffered = True
        base = list(range(600))
        with patch.multiple(g, PREFILL=32, EDIT_TAIL=63):
            self.check_branch(base + [33] * 16, 0)
            # Normal continuations use verified answer rows and draft states.
            # Simulate the new boundary by setting a shorter writable tail.
            with patch.object(g, "EDIT_TAIL", 20):
                self.check_branch(base + [33] * 16 + [88] * 20, 616)
                self.check_branch(base + [33] * 16 + [88] * 20 + [12] * 20, 636)
            self.check_branch(base + [33] * 16 + [88] * 4 + [22] * 10, 620)
            self.check_branch(base[:583] + [18] * 33, 583)

    def test_mixed_edits_preserve_every_state_and_never_skip_a_changed_token(self):
        self.buffered = True
        rng = random.Random(21017)
        tokens = list(range(600))
        with patch.multiple(g, PREFILL=32, EDIT_TAIL=63):
            self.check_branch(tokens, 0)
            for _ in range(120):
                start = rng.randrange(400, min(655, len(tokens)) + 1)
                amended = tokens[:start] + [
                    rng.randrange(666, 1000) for _ in range(rng.randrange(1, 98))
                ]
                amended[start] = 1000 if tokens[start : start + 1] != [1000] else 1001
                self.reads.clear()
                list(g.generate(None, None, amended, prefix=self.prefix, limit=1))
                self.assertLessEqual(self.prefix["reused"], start)
                anchor = self.prefix["entries"][0][0]
                self.assertEqual(anchor[1][0][0].flatten().tolist(), amended[-63:])
                self.assertEqual(anchor[1][3].view()[0].flatten().tolist(), amended)
                self.assertEqual(anchor[2][0].flatten().tolist(), amended[-63:])
                tokens = amended

    def test_retry_can_reuse_every_completed_chunk_after_disconnect(self):
        tokens = list(range(743))
        gen = g.generate(None, None, tokens, prefix=self.prefix, limit=1)
        for _ in range(3):
            self.assertEqual(next(gen), [])
        gen.close()
        self.assertEqual(self.reads[-1], (256, 128))
        self.reads.clear()
        gen = g.generate(None, None, tokens, prefix=self.prefix, limit=1)
        for block in gen:
            if block:
                break
        gen.close()
        self.assertEqual(self.prefix["reused"], 384)
        self.assertEqual(self.reads[0], (384, 128))
        npair = self.prefix["archive"].recover(251)[0]
        self.assertEqual(npair[0].flatten().tolist(), tokens[188:251])

    def test_last_speculative_block_does_not_grow_past_window(self):
        gen = g.generate(None, None, list(range(1021)), prefix=self.prefix, limit=3)
        count = 0
        for block in gen:
            count += len(block)
            if count >= 3:
                break
        gen.close()
        self.assertTrue(all(start + rows <= 1024 for start, rows in self.reads), self.reads)
        self.assertEqual(count, 3)

    def test_non_aligned_reused_prefix_still_logs_progress(self):
        tokens = list(range(1000))
        gen = g.generate(None, None, tokens[:233], prefix=self.prefix, limit=1)
        for block in gen:
            if block:
                break
        gen.close()
        with self.assertLogs(level="INFO") as logs:
            gen = g.generate(None, None, tokens, prefix=self.prefix, limit=1)
            for block in gen:
                if block:
                    break
            gen.close()
        self.assertEqual(self.prefix["reused"], 233)
        self.assertTrue(any("/1000 tokens" in line for line in logs.output), logs.output)
