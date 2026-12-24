from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import trajectory


class CumulativeReading(unittest.TestCase):
    def test_only_first_long_request_not_followup_replays(self):
        lines = """
        slot print_timing: id  1 | task 15 | prompt processing, n_tokens =   2048, progress = 0.01, t =  12.14 s / 168.73 tokens per second
        slot print_timing: id  1 | task 15 | prompt processing, n_tokens =   4096, progress = 0.02, t =  28.38 s / 144.35 tokens per second
        slot print_timing: id  1 | task 32 | prompt processing, n_tokens =   2048, progress = 0.01, t =  15.84 s / 129.29 tokens per second
        """
        self.assertEqual(trajectory.meta(lines), {2048: 12.14, 4096: 28.38})

    def test_m1_ignores_later_edits(self):
        lines = """
        Reading prompt (258049 tokens, 0 reused)
          512/258049 tokens (2.978 s, 16.52 GiB peak MLX)
          1024/258049 tokens (5.973 s, 16.52 GiB peak MLX)
          1536/258049 tokens (8.999 s, 16.54 GiB peak MLX)
          2048/258049 tokens (12.127 s, 16.62 GiB peak MLX)
        Read 258049 new tokens in 2433.194 s
        Reading prompt (258049 tokens, 256869 reused)
          257381/258049 tokens (8.0 s, 22.6 GiB peak MLX)
        """
        self.assertEqual(trajectory.m1(lines)[2048], 12.127)
        self.assertNotIn(257381, trajectory.m1(lines))

    def test_no_interpolation_or_duplicate_counts(self):
        a = {10: 3, 20: 8, 40: 19}
        b = {5: 1, 10: 2, 15: 3, 20: 4, 30: 6}
        self.assertEqual(list(trajectory.common(a, b)), [(10, 3, 2), (20, 8, 4)])
        with self.assertRaises(ValueError):
            list(trajectory.common(a, {10: 2, 20: 1}))

    def test_partial_progress_stays_distinct_from_throughput(self):
        left, right = {2048: 12, 4096: 35, 4158: 40}, {2048: 8, 4096: 20, 4159: 24}
        point = trajectory.last_shared(left, right)
        self.assertEqual(point["tokens"], 4096)
        self.assertAlmostEqual(point["read_ratio"], 1.75)
        self.assertNotIn("tps", point)
        self.assertNotIn("first_text", point)

    def test_vanilla_failure_needs_both_device_and_client_evidence(self):
        device = "kIOGPUCommandBufferCallbackErrorOutOfMemory\nfailed to process speculative batch"
        client = "RuntimeError: {'code': 500, 'message': 'decode() failed: failed to process speculative batch'}"
        self.assertTrue(trajectory.memory_error(device, client))
        for a, b in ((device, ""), ("", client), ("unrelated", client), (device, "TimeoutError")):
            self.assertFalse(trajectory.memory_error(a, b))
