"""Exercise serialization and selection without loading any actual model."""

from collections import deque, namedtuple
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from conversations import ConversationCache, Snapshot

History = namedtuple("History", "storage end")


def matching(a, b, start):
    stop = min(len(a) - 1, len(b))
    return next((i for i in range(start, stop) if a[i] != b[i]), stop)


def state(document, length=80):
    tokens = [1, 2] + [document] * (length - 2)
    global_array = np.arange(length * 8, dtype=np.float16).reshape(1, 2, length, 4)
    # Multiple active views must all refer to a single backing store on restore.
    storage = dict(high=length, arrays=[global_array, global_array + document])
    global_kv = History(storage, length)
    sliding = (global_array[:, :, -4:, :], global_array[:, :, -4:, :] + document)
    hidden = np.ones((4, 8), np.float16) * document
    kv = {0: sliding, 3: global_kv}
    draft = {0: sliding}
    earlier = {0: sliding, 3: global_kv._replace(end=length - 2)}
    at = (length - 6, {0: sliding}, [hidden])
    current = (tokens, kv, [hidden], draft)
    anchor = (tokens[:-2], earlier, [hidden], {}, at)
    archive = SimpleNamespace(prompt=tokens, globals={3: global_kv}, failed=False, parts=[1])
    return dict(file=None, entries=deque([[anchor, current, None]], maxlen=2), archive=archive)


def pool(threshold=64):
    return ConversationCache(threshold, np, matching)


class Storage(unittest.TestCase):
    def test_round_trip_and_no_named_file(self):
        s = state(40)
        latest = s["entries"][0][1]
        frozen = Snapshot(s)
        self.addCleanup(frozen.close)
        self.assertEqual(os.fstat(frozen.file.fileno()).st_nlink, 0)
        self.assertFalse(s["archive"].globals)
        self.assertEqual(frozen.size, 80 * 8 * 2 * 2 + 4 * 8 * 2 * 3)
        restored = frozen.restore(np)
        self.assertTrue(frozen.file.closed)
        first, last, replay = restored["entries"][0]
        self.assertEqual(restored["entries"].maxlen, 2)
        self.assertIsNone(replay)
        self.assertEqual(first[0], latest[0][:-2])
        self.assertEqual(first[1][3].end, 78)
        self.assertIs(first[1][3].storage, last[1][3].storage)
        self.assertIs(last[1][3].storage, restored["archive"].globals[3].storage)
        self.assertIs(last[1][0][0], last[3][0][0])
        self.assertIs(first[2][0], last[2][0])
        self.assertEqual(first[4][0], 74)
        np.testing.assert_array_equal(first[4][2][0], latest[2][0])
        np.testing.assert_array_equal(last[1][0][1], latest[1][0][1])
        np.testing.assert_array_equal(
            last[1][3].storage["arrays"][1], latest[1][3].storage["arrays"][1]
        )

    def test_short_write_retried_and_short_read_rejected(self):
        actual = os.pwrite
        with patch("conversations.os.pwrite", lambda fd, data, start: actual(fd, data[:17], start)):
            frozen = Snapshot(state(24))
        self.addCleanup(frozen.close)
        frozen.file.truncate(frozen.size - 2)
        with self.assertRaises(OSError):
            frozen.restore(np)
        self.assertTrue(frozen.file.closed)

    def test_out_of_space_does_not_take_ownership_of_live_arrays(self):
        saved = state(11)
        with self.assertRaises(OSError):
            Snapshot(saved, max_bytes=24)
        self.assertIn(3, saved["archive"].globals)


class Routing(unittest.TestCase):
    def test_two_projects_with_shared_libraries_can_resume_independently(self):
        router = ConversationCache(64, np, matching, resident_tokens=256)
        self.addCleanup(router.close)
        first, second = state(5, 108), state(9, 110)
        a = first["archive"].prompt
        b = second["archive"].prompt
        b[:24] = a[:24]
        router.select(first, b, 8)
        self.assertIsNotNone(router.parked)
        self.assertNotIn("archive", first)
        first.update(second)
        for prompt in (a, b, a):
            router.select(first, prompt + [100], 8)
            self.assertEqual(first["archive"].prompt, prompt)
            self.assertIsNotNone(router.parked)

    def test_an_ordinary_short_followup_to_a_shortened_source_stays_live(self):
        router = ConversationCache(64, np, matching, resident_tokens=256)
        self.addCleanup(router.close)
        live = state(1, 140)
        prompt = live["archive"].prompt[:40] + [3] * 26
        chosen = router.select(live, prompt, 8)
        self.assertIs(chosen, live)
        self.assertIsNone(router.parked)
        self.assertIn("archive", live)

    def test_switching_in_memory_preserves_last_projected_states_and_older_edit(self):
        live = state(6)
        resident = ConversationCache(64, np, matching, resident_tokens=200)
        self.addCleanup(resident.close)
        old = live["entries"][0]
        draft = object()
        live["draft_history"] = draft
        second = state(7)
        with patch("conversations.os.pwrite", side_effect=AssertionError("unexpected disk spill")):
            resident.select(live, second["archive"].prompt, 10)
            self.assertNotIn("entries", live)
            live.update(second)
            resident.select(live, [1, 2] + [6] * 90, 16)
            self.assertIs(live["entries"][0], old)
            self.assertIs(live["draft_history"], draft)
            resident.select(live, second["archive"].prompt, 28)
            self.assertIs(live["entries"], second["entries"])

    def test_growth_demotes_resident_session_before_it_can_overrun_the_limit(self):
        live = state(6)
        resident = ConversationCache(64, np, matching, resident_tokens=200)
        self.addCleanup(resident.close)
        second = state(7)
        resident.select(live, second["archive"].prompt, 16)
        live.update(second)
        old = resident.parked
        resident.select(live, [1, 2] + [7] * 116, 32)
        self.assertIsNot(old, resident.parked)
        self.assertIsInstance(resident.parked, Snapshot)
        self.assertEqual(resident.parked.archive.prompt[-1], 6)
        self.assertEqual(live["archive"].prompt[-1], 7)
        resident.select(live, [1, 2] + [6] * 83, 12)
        self.assertEqual(live["archive"].prompt[-1], 6)

    def test_buffer_capacity_counts_even_when_the_prompt_has_shrunk(self):
        live = state(6, 165)
        live["archive"].prompt = live["archive"].prompt[:80]
        resident = ConversationCache(64, np, matching, resident_tokens=200)
        self.addCleanup(resident.close)
        resident.select(live, [1, 2] + [7] * 78, 16)
        self.assertIsInstance(resident.parked, Snapshot)

    def test_working_on_a_short_request_does_not_displace_long_history(self):
        live = state(6)
        router = pool()
        sub = router.select(live, [1, 2, 77, 99], 8)
        self.assertIsNot(sub, live)
        sub.update(state(55, 20))
        self.assertIs(router.select(live, [1, 2, 88, 99], 8), sub)
        self.assertIsNone(router.parked)
        self.assertIs(router.select(live, [1, 2] + [6] * 90, 12), live)
        self.assertEqual(live["archive"].prompt[-1], 6)
        self.assertIsNone(router.side)

    def test_two_large_threads_and_a_branch(self):
        live = state(6)
        router = pool()
        self.addCleanup(router.close)
        other = [1, 2] + [9] * 85
        self.assertIs(router.select(live, other, 9), live)
        self.assertNotIn("archive", live)
        live.update(state(9))
        disk = router.parked
        result = router.select(live, [1, 2] + [6] * 68 + [3], 18)
        self.assertTrue(disk.file.closed)
        self.assertIs(result, live)
        self.assertEqual(result["archive"].prompt[-1], 6)
        self.assertEqual(result["entries"][0][1][2][0][-1, -1], 6)
        result = router.select(live, other, 9)
        self.assertEqual(result["archive"].prompt[-1], 9)
        self.assertEqual(result["entries"][0][1][2][0][-1, -1], 9)
        old = router.parked.file
        router.close()
        self.assertTrue(old.closed)

    def test_prefers_the_longest_exact_branch_when_both_match(self):
        router = pool()
        self.addCleanup(router.close)
        old = state(7)
        router.parked = Snapshot(old)
        live = state(8)
        live["archive"].prompt[2:38] = [7] * 36
        router.select(live, [1, 2] + [7] * 78 + [90], 9)
        self.assertEqual(live["archive"].prompt[-1], 7)

    def test_read_failure_falls_back_to_a_cold_conversation(self):
        live = state(6)
        router = pool()
        self.addCleanup(router.close)
        router.parked = Snapshot(state(7))
        router.parked.file.truncate(5)
        with self.assertLogs(level="WARNING"):
            result = router.select(live, [1, 2] + [7] * 78, 9)
        self.assertNotIn("entries", result)
        self.assertNotIn("archive", result)

    def test_storage_unavailable_and_disabled_modes(self):
        live = state(2)
        other = [1, 2] + [5] * 80
        router = pool(0)
        self.assertIs(router.select(live, other, 9), live)
        self.assertIsNone(router.parked)
        self.assertEqual(live["archive"].prompt[-1], 2)
        router = pool()
        with (
            self.assertLogs(level="WARNING"),
            patch("conversations.os.pwrite", side_effect=OSError("test")),
        ):
            result = router.select(live, other, 9)
        self.assertIsNone(router.parked)
        self.assertNotIn("archive", result)

    def test_keeps_turns_with_substantial_overlap_in_memory(self):
        router = pool()
        live = state(8)
        result = router.select(live, [1, 2] + [8] * 45 + [7] * 40, 32)
        self.assertIs(result, live)
        self.assertIn("entries", result)
        self.assertIsNone(router.parked)
