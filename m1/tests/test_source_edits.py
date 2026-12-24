"""Check that the long coding trial changes just one line in each selected function."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import workload as w
import source_edits as edits


class SourceEdits(unittest.TestCase):
    def test_balanced_pairs_use_the_actual_source(self):
        source = "".join(w.record(i) for i in range(10000, 10072))
        cases = list(edits.pairs(source))
        self.assertEqual(len(cases), 24)
        self.assertEqual([pair[1] for pair in cases[::2]], ["path", "excerpt"] * 6)
        for i, (left, right) in enumerate(zip(cases[::2], cases[1::2])):
            expected_name = f"{10003 + 6 * i:05}"
            self.assertEqual(left[0], expected_name)
            self.assertEqual(right[0], expected_name)
            self.assertEqual(left[-1], right[-1])
            self.assertIn("else None", left[-1])
            self.assertIn(f"route_{expected_name}", left[-1])
            prompts = {record[1]: record[2] for record in (left, right)}
            self.assertNotIn("shard =", prompts["path"])
            self.assertIn("shard =", prompts["excerpt"])
            self.assertTrue(prompts["excerpt"].startswith(prompts["path"]))
            self.assertIn(f"region_{expected_name}/routing.py", prompts["path"])

    def test_two_passes_avoid_a_free_cache_hit_for_the_second_variant(self):
        source = "".join(w.record(i) for i in range(10000, 10072))
        cases = list(edits.schedule(source))
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({x[0] for x in cases[:12]}), 12)
        for left, right in zip(cases, cases[12:]):
            self.assertEqual(left[0], right[0])
            self.assertNotEqual(left[1], right[1])
        for left, right in zip(cases, cases[1:]):
            self.assertNotEqual(left[0], right[0])

    def test_a_substituted_constant_fails_even_if_the_requested_edit_is_correct(self):
        expected = "def route_11223(job, weights):\n    return weights[3] if job.ready else None"
        row = dict(content=expected + "\n", tools=[], finish="stop")
        self.assertTrue(edits.exact(row, expected))
        self.assertFalse(edits.exact(dict(row, finish="length"), expected))
        self.assertFalse(edits.exact(dict(row, content=expected.replace("[3]", "[1]")), expected))
        wrapped = "```py\n" + expected + "\n```"
        self.assertFalse(edits.exact(dict(row, content=wrapped), expected))
