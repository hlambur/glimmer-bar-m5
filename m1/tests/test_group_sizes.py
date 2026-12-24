"""A kernel configuration must fit the 32 KiB of threadgroup memory on this GPU."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/experiments"))
import qkv


class Schedule(unittest.TestCase):
    def test_reject_shared_memory_overflow(self):
        self.assertFalse(qkv.allowed("shared4p8", 64, 64))
        self.assertTrue(qkv.allowed("shared4p0", 64, 64))
        self.assertTrue(qkv.allowed("shared4p0v4", 64, 32))
        self.assertFalse(qkv.allowed("shared4p8v3", 64, 32))
        self.assertTrue(qkv.allowed("shared4p8v8", 64, 48))
        self.assertTrue(qkv.allowed("shared5p8", 96, 32))

    def test_padded_vectorization(self):
        src = qkv.variant("shared4p0v8", True)
        self.assertIn("padK = 0;", src)
        self.assertIn("padV = 0;", src)
        self.assertEqual(src.count("kLoadThreads, 8>;"), 2)
        self.assertIn("fast::exp2(Stile.", src)
