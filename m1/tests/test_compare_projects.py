from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import verify


class Switching(unittest.TestCase):
    def rows(self):
        names = "a_open title status label a_return b_open a_switch b_switch a_again b_again".split()
        records = {}
        for i, name in enumerate(names, 1):
            item = dict(
                case=name,
                prompt=34000,
                ids=name,
                elapsed=2 * i,
                ttft=i,
                cached=33792,
                seed=41,
                tokens=5,
                content="CODE",
            )
            if "_" in name:
                item.update(answers=["CODE"], correct=True)
            records[name] = item
        return records

    def test_interruption_and_switch_do_not_include_initial_reads(self):
        rows = self.rows()
        rows["a_switch"].update(cached=0)
        rows["b_again"].update(content="DEAD", correct=False)
        out = verify.switch_report(rows)
        self.assertEqual(out["return_ttft"], 5)
        self.assertEqual(out["switch_ttft"], 8.5)
        self.assertEqual(out["switch_elapsed"], 17)
        self.assertEqual(out["switch_reuse"], 3)
        self.assertEqual(out["passed"], 6)
        self.assertEqual(out["scored"], 7)
        self.assertEqual(out["open_elapsed"], 14)

    def test_scoring_is_rechecked(self):
        rows = self.rows()
        rows["a_open"]["content"] = "broken"
        with self.assertRaises(AssertionError):
            verify.switch_report(rows)

    def test_writing_stats_split_quality_and_speed(self):
        rows = [
            dict(case="edit_1", ttft=1, elapsed=3, correct=False, cached=2),
            dict(case="edit_2", ttft=2, elapsed=5, correct=True, cached=1),
        ]
        out = verify.task_stats(rows)
        self.assertEqual(
            (out["passed"], out["scored"], out["median_ttft"], out["median_elapsed"]), (1, 2, 1.5, 4)
        )
