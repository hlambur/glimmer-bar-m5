"""The coverage check must be independent of the runtime's cache lookup."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import prefix_report as report


class PromptReplay(unittest.TestCase):
    def test_shared_sequence_keeps_the_last_input_for_prediction(self):
        self.assertEqual(report.common([4, 5, 6], [4, 5, 6, 8]), 3)
        self.assertEqual(report.common([4, 5, 6], [4, 5, 6]), 2)
        self.assertEqual(report.common([4, 5, 6], [4, 5]), 1)
        self.assertEqual(report.common([4, 5, 6], [4, 1, 6]), 1)
        self.assertEqual(report.common([], [4, 5]), 0)

    def test_report_does_not_let_an_extra_hit_cancel_out_a_miss(self):
        rows = [
            dict(case="first", shared=0, cached=0, prompt=1000),
            dict(case="new", shared=1000, cached=988, prompt=1200),
            dict(case="old", shared=980, cached=1000, prompt=1210),
        ]
        totals = report.summary(rows)
        self.assertEqual(totals["shared_requests"], 2)
        self.assertEqual(totals["fully_reused"], 1)
        self.assertEqual(totals["shortfall"], {"new": 12})
        self.assertEqual(totals["additional_reuse"], {"old": 20})
