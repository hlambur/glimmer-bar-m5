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
        self.scores = []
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

    def target(self, weights, ids, cache, pos, paths=None, *, need_logits=True):
        self.reads.append((pos, len(ids)))
        self.scores.append(need_logits)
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
        return logits if need_logits else None, values.reshape(len(ids), 1)

    def test_only_the_last_prompt_piece_and_verification_need_logits(self):
        list(g.generate(None, None, list(range(420)), prefix=self.prefix, limit=3))
        self.assertEqual(self.scores, [False, False, False, True, True])

    def test_shared_file_fork_is_single_use_and_requires_matching_ids_and_a_draft_window(self):
        start = list(range(42))
        base = mx.array(start, dtype=mx.float16).reshape(1, 1, -1, 1)
        kv = {0: (base, base), 3: (base, base)}
        for text, expected in [
            (start + [98] * 63, 42),
            (start + [11] * 62, 0),
            (start[:-1] + [55] * 125, 0),
        ]:
            state = {"fork": (start, kv.copy())}
            self.reads.clear()
            list(g.generate(None, None, text, prefix=state, limit=1))
            self.assertEqual(self.reads[0][0], expected)
            self.assertEqual(state["reused"], expected)
            self.assertNotIn("fork", state)
            self.assertEqual(state["entries"][0][1][1][3][0].flatten().tolist(), text)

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

    def test_shared_files_and_conflicting_suffixes_survive_switches(self):
        from conversations import ConversationCache

        first = list(range(128)) + [210] * 512
        second = list(range(128)) + [360] * 514
        self.buffered = True
        for capacity in (0, 2000):
            router = ConversationCache(256, mx, g.overlap, resident_tokens=capacity)
            live = {}
            try:
                with patch.multiple(g, PREFILL=32, EDIT_TAIL=63):
                    for tokens, expected in [
                        (first, 0),
                        (second, 128),
                        (first + [444], len(first)),
                        (second + [333], len(second)),
                        (first + [555], len(first)),
                    ]:
                        selected = router.select(live, tokens, 12)
                        list(g.generate(None, None, tokens, prefix=selected, limit=1))
                        self.assertEqual(selected["reused"], expected)
                        point = selected["entries"][0][1]
                        self.assertEqual(point[1][3].view()[0].flatten().tolist(), tokens)
                        self.assertEqual(point[1][0][0].flatten().tolist(), tokens[-63:])
            finally:
                router.close()
                if "archive" in live:
                    live["archive"].file.close()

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

    def test_last_prediction_skips_the_assistant_and_only_commits_its_input(self):
        tokens = list(range(103))
        with patch.object(g, "propose", side_effect=AssertionError("nothing left to speculate")):
            generated = list(g.generate(None, None, tokens, prefix=self.prefix, limit=2))
        self.assertEqual(generated, [[0], [0]])
        self.assertEqual(self.reads, [(0, 103), (103, 1)])
        self.assertEqual(self.prefix["entries"][0][1][0], tokens + [0])

    def test_short_output_cannot_push_unrequested_guesses_into_saved_prefix(self):
        for length in (3, 4, 7, 8, 12):
            with self.subTest(length=length):
                tokens = list(range(100))
                self.reads.clear()
                prefix = {}
                answer = list(g.generate(None, None, tokens, prefix=prefix, limit=length))
                self.assertEqual(sum(map(len, answer)), length)
                self.assertEqual(prefix["entries"][0][1][0], tokens + [0] * (length - 1))
                self.assertEqual(
                    max(start + n for start, n in self.reads), len(tokens) + length - 1
                )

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

    def test_speculative_edits_are_rejected_before_any_output_or_cache_update(self):
        observed = []

        def observe(weights, ids, *args, **kw):
            observed.extend(ids.tolist())
            return self.target(weights, ids, *args, **kw)

        prompt = [125] * 60
        with (
            patch.multiple(g, COPY_MIN=6, EDIT_PROPOSALS=True, COPY_GUESS=True),
            patch.object(g, "target", observe),
        ):
            blocks = list(
                g.generate(
                    None,
                    None,
                    prompt,
                    prefix=self.prefix,
                    limit=24,
                    edit_tokens=lambda: [0] * 8 + [2] * 24,
                )
            )
        self.assertIn(2, observed)
        self.assertEqual(sum(blocks, []), [0] * 24)
        self.assertEqual(prompt, [125] * 60)
        expected = prompt + [0] * 23
        saved = self.prefix["entries"][0][1]
        self.assertEqual(saved[0], expected)
        self.assertEqual(saved[1][3][0].flatten().tolist(), expected)

    def test_non_greedy_or_tool_clients_skip_the_optional_text_transform(self):
        def forbidden():
            self.fail("unexpected suggestion on a sampled or tool request")

        with patch.multiple(g, COPY_MIN=6, EDIT_PROPOSALS=True):
            for opts in (dict(temperature=0.7), dict(tools=True)):
                blocks = list(
                    g.generate(None, None, [120] * 62, limit=3, edit_tokens=forbidden, **opts)
                )
                self.assertEqual(len(sum(blocks, [])), 3)

    def test_first_target_token_can_start_a_verified_edit(self):
        def unexpected(*args):
            self.fail("the proposed source already starts with the verified anchor")

        with patch.multiple(g, COPY_MIN=6, EDIT_PROPOSALS=True, propose=unexpected):
            blocks = list(
                g.generate(
                    None,
                    None,
                    [120] * 62,
                    prefix=self.prefix,
                    thinking=False,
                    limit=24,
                    edit_tokens=lambda: [0] * 80,
                )
            )
        self.assertEqual(blocks, [[0], [0] * 23])
        self.assertEqual(self.reads, [(0, 62), (62, 23)])

    def test_first_token_agreement_does_not_commit_a_wrong_second_token(self):
        prompt = [120] * 62
        with patch.multiple(g, COPY_MIN=6, EDIT_PROPOSALS=True):
            blocks = list(
                g.generate(
                    None,
                    None,
                    prompt,
                    prefix=self.prefix,
                    thinking=False,
                    limit=24,
                    edit_tokens=lambda: [0] + [3] * 28,
                )
            )
        self.assertEqual(self.reads[:2], [(0, 62), (62, 23)])
        self.assertEqual(sum(blocks, []), [0] * 24)
        self.assertEqual(self.prefix["entries"][0][1][0], prompt + [0] * 23)
