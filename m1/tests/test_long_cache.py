"""Use real MLX arrays to exercise rewinds, retries and temporary edit history."""

from collections import deque
import sys, unittest
from pathlib import Path
import numpy as np
import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer
from buffer_kv import extend
from rolling_archive import FileArchive


def tensor(seq):
    return mx.array(list(seq), dtype=mx.float16).reshape(1, 1, -1, 1) + mx.arange(
        8, dtype=mx.float16
    ).reshape(1, 2, 1, 4)


def history(end):
    return extend(None, (tensor(range(end)), tensor(range(end, 2 * end))), 256)


class LongCache(unittest.TestCase):
    def test_shared_source_starts_from_a_detached_immutable_global_prefix(self):
        from conversations import ConversationCache

        old_device = mx.default_device()
        self.addCleanup(mx.set_default_device, old_device)
        mx.set_default_device(mx.cpu)
        a = FileArchive(list(range(120)), 8, mx)
        full = history(120)
        local = tensor(range(120))
        kv = {0: (local, local + 1), 3: full}
        a.capture(120, kv, True)
        a.finish(kv)
        self.addCleanup(a.file.close)
        saved = deque([[None, (a.prompt, kv, [], {}), None]], maxlen=2)
        active = dict(archive=a, entries=saved)
        router = ConversationCache(64, mx, glimmer.overlap, resident_tokens=500)
        self.addCleanup(router.close)
        prompt = list(range(25)) + [501] * 95
        router.select(active, prompt, 10)
        self.assertIsNotNone(router.parked)
        ids, branch = active["fork"]
        self.assertEqual(ids, prompt[:25])
        self.assertIsInstance(branch[3], tuple)
        self.assertEqual(branch[3][0].shape[2], 25)
        self.assertEqual(branch[0][0].shape[2], 7)
        self.assertEqual(branch[0][0][0, 0, -1, 0].item(), 24)
        new = extend(branch[3], (tensor([400]), tensor([401])), 256)
        self.assertIsNot(new.storage, full.storage)
        self.assertEqual(new.view()[0][0, 0, -1, 0].item(), 400)
        self.assertEqual(full.view()[0][0, 0, 25, 0].item(), 25)

    def test_strided_round_trip(self):
        a = FileArchive(list(range(45)), 8, mx)
        global_kv = history(45)
        for i in range(9, 46, 9):
            local = tensor(range(max(0, i - 16), i))
            kv = {0: (local, local + 2), 1: (local - 1, local + 8), 3: global_kv.shorter(i)}
            a.capture(i, kv, True)
        a.finish(kv)
        self.addCleanup(a.file.close)
        restored = a.recover(24)
        self.assertEqual(restored[3].end, 24)
        for t, delta in zip(restored[0] + restored[1], (0, 2, -1, 8)):
            np.testing.assert_array_equal(np.array(t), np.array(tensor(range(17, 24)) + delta))

    def test_restoring_39_layers_only_allocates_one_window(self):
        # A strided NumPy-to-MLX conversion can copy the entire packed backing
        # allocation for each of 78 tensors. Measure real device allocations.
        a = FileArchive(list(range(128)), 128, mx)
        x = mx.ones((1, 2, 128, 128), dtype=mx.float16)
        layers = {i: (x, x) for i in range(52) if i % 4 != 3}
        a.capture(128, layers, True)
        self.addCleanup(a.file.close)
        mx.synchronize()
        before = mx.get_active_memory()
        data = a.recover(128)
        mx.eval(data)
        used = mx.get_active_memory() - before
        self.assertEqual(len(data), 39)
        self.assertLess(used, 12 * 1024**2, f"Recovered 5 MiB used {used / 2**20:.1f} MiB")

    def test_rewind_releases_future_snapshots_before_overwrite(self):
        self.assertTrue(
            hasattr(glimmer, "own_prefix"),
            "Large edited prefixes currently copy every global key and value",
        )
        full = history(140)
        base = full.shorter(87)
        anchor = (list(range(87)), {3: base}, [mx.arange(87)], {}, (75, {}, [mx.arange(75)]))
        latest = (list(range(140)), {3: full}, [], {})
        saved = deque([[anchor, latest, None]], maxlen=2)
        prefix = {"entries": saved}
        cache = {3: base}
        glimmer.own_prefix(prefix, cache, 87)
        new = extend(cache[3], (tensor([777]), tensor([778])), 256)
        self.assertIs(new.storage, full.storage)
        self.assertEqual(new.view()[0][0, 0, -1, 0].item(), 777)
        for entry in saved:
            for point in filter(None, entry):
                self.assertLessEqual(len(point[0]), 87)
        self.assertNotEqual(glimmer.cached_prefix(list(range(145)), saved, None)[0], 140)

    def test_do_not_overwrite_system_or_other_live_snapshots(self):
        self.assertTrue(hasattr(glimmer, "own_prefix"))
        full = history(120)
        earlier = full.shorter(100)
        system = (list(range(120)), {3: full}, [], {})
        cache = {3: earlier}
        glimmer.own_prefix({"entries": deque(), "system": system}, cache, 100)
        edited = extend(cache[3], (tensor([999]), tensor([997])), 256)
        self.assertIsNot(edited.storage, full.storage)
        self.assertEqual(full.view()[0][0, 0, 100, 0].item(), 100)
