"""The large-project recovery probe must fit without truncating the answer."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import installed_resume as probe


class ParkProbe(unittest.TestCase):
    def test_conflicting_tags_and_changed_questions(self):
        cases = list(probe.cases())
        self.assertEqual([x[0] for x in cases], ["a_mark", "b_mark", "a_read", "b_read", "a_again"])
        self.assertEqual(cases[0][2], cases[-1][2])
        self.assertNotEqual(cases[0][2], cases[1][2])
        prev = {}
        for key, msgs, expected, minimum in cases:
            ids = probe.w.encode(probe.w.render(msgs))
            self.assertLessEqual(len(ids) + probe.LIMIT, 262144)
            self.assertIn(expected, msgs[-3]["content"])
            self.assertNotIn(expected, msgs[-1]["content"])
            project = key[0]
            if project in prev:
                before = prev[project]
                self.assertNotEqual(before, ids)
                common = next(
                    (i for i, (a, b) in enumerate(zip(before, ids)) if a != b),
                    min(len(before), len(ids)),
                )
                self.assertGreaterEqual(common, minimum)
                self.assertGreaterEqual(minimum, 250000 if project == "a" else 32768)
            prev[project] = ids
