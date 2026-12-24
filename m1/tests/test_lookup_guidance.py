from pathlib import Path
import sys
import unittest
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import lookup_guidance as guide


class LookupGuidance(unittest.TestCase):
    def test_same_hidden_values_for_each_question_style_without_giving_them_away(self):
        groups = defaultdict(dict)
        requests = list(guide.cases())
        self.assertEqual(Counter(x[0] for x in requests), {"symbol": 12, "single": 36, "location": 36})
        self.assertEqual(len({(style, names) for style, names, _, _ in requests}), 84)
        for style, names, msgs, expected in requests:
            task = msgs[-1]["content"]
            self.assertEqual(msgs[:2], requests[0][2][:2])
            self.assertEqual(len(names), 3 if style == "symbol" else 1)
            for key, val in zip(names, expected, strict=True):
                self.assertIn("MANIFEST_" + key, task)
                self.assertNotIn(val, task)
                self.assertNotIn(val, msgs[1]["content"])
                self.assertIn(f"MANIFEST_{key} = '{val}'", msgs[0]["content"])
                self.assertNotIn(key, groups[style])
                groups[style][key] = val
                if style == "location":
                    self.assertIn("services/region_" + key + "/routing.py", task)
        self.assertEqual(groups["symbol"], groups["single"])
        self.assertEqual(groups["symbol"], groups["location"])

    def test_correct_position_and_exact_answers_are_distinct(self):
        expected = ["A", "B", "C"]
        self.assertEqual(guide.score("A B C\n", expected, "stop"), (3, True))
        self.assertEqual(guide.score("C B A", expected, "stop"), (1, False))
        self.assertEqual(guide.score("A B C D", expected, "stop"), (0, False))
        self.assertEqual(guide.score("A B C", expected, "length"), (0, False))
