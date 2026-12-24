import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import paired
import verify


class Pairs(unittest.TestCase):
    def test_primary_always_uses_unmodified_recipe(self):
        plan = list(paired.plan())
        self.assertEqual(len(plan), 16)
        for i in range(8):
            left, right = plan[i * 2 : i * 2 + 2]
            self.assertEqual(left[2:], right[2:])
            self.assertEqual(left[3], 21 + i)
            self.assertEqual(left[0], "m1" if i % 2 else "meta")
            self.assertEqual(
                {a[0]: a[1] for a in (left, right)}, {"meta": "meta-auto", "m1": "default"}
            )

    def test_mismatched_inputs_do_not_qualify(self):
        record = dict(ids="abc", prompt=2048, case="code", tokens=128)
        verify.matched(record, record, 128)
        for change in (
            dict(ids="def"),
            dict(prompt=2047),
            dict(tokens=127),
            dict(case="prose"),
            dict(ids=None),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify.matched(record, record | change, 128)
        with self.assertRaises(ValueError):
            verify.matched(record | dict(ids=None), record | dict(ids=None))
