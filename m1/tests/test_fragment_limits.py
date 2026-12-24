"""Keep projection trials below the Apple7 register spill cliff."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/experiments"))
import slabs


class FragmentLimits(unittest.TestCase):
    def test_only_practical_register_layouts_are_submitted(self):
        for m in (8, 16, 24, 32, 34, 46, 56, 64, 128, 512):
            cfgs = list(slabs.schedules(m))
            self.assertTrue(cfgs)
            for height, strips, rem in cfgs:
                self.assertLessEqual(height * strips, 16)
                self.assertLessEqual(height, 4)
                if not rem:
                    self.assertEqual(((m + 7) // 8) % height, 0)
