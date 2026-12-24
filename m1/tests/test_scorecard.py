import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import scorecard as board


class Scorecard(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "artifacts": {"wheel": "wheel_a", "version": "0.1"},
            "command": ["muse-inference", "serve"],
            "model_sha256": "weights",
            "context": 131072,
            "startup": 4.2,
        }
        self.report = dict(
            baseline="muse-inference serve",
            settings=self.settings,
            worker=dict(context=131072, concurrency=4, dflash_n_draft=7),
        )

    def test_different_startup_times_are_allowed_and_model_changes_are_rejected(self):
        other = self.report | dict(settings=self.settings | dict(startup=4.1))
        self.assertEqual(board.reference(self.report), board.reference(other))
        for key, value in [
            ("baseline", "repacked copy"),
            ("settings", self.settings | dict(command=["muse-inference", "serve", "--extra"])),
            ("settings", self.settings | dict(artifacts={"wheel": "wheel_b"})),
            ("worker", self.report["worker"] | dict(concurrency=1)),
        ]:
            with self.assertRaises(ValueError):
                board.check_controls({"a": self.report, "b": other | {key: value}})

    def test_capacity_requires_the_last_real_token_on_each_attempt(self):
        row = dict(prompt=262016, cached=258090, tokens=128, correct=True)
        board.boundary(row)
        for change in (dict(tokens=127), dict(prompt=262015), dict(cached=0), dict(correct=False)):
            with self.assertRaises(ValueError):
                board.boundary(row | change)

    def test_capped_writing_tokens_do_not_stand_in_for_a_completed_answer(self):
        r = dict(
            elapsed=8,
            median_visible=None,
            visible_answers=0,
            finishes=["length"],
            tokens=192,
            cases=["write"],
            generated_tps=24,
            reasoning_characters=601,
        )
        choice = board.summarize(dict(muse=r, m1=r, elapsed_ratio=1.0, matched_inputs=True))
        self.assertEqual(choice["muse"]["visible_answers"], 0)
        self.assertIsNone(choice["muse"]["median_visible"])
        self.assertEqual(choice["muse"]["limited"], 1)
        self.assertIsNone(choice["muse"]["passed"])

    def test_flat_export_preserves_failures_and_never_exposes_answer_text(self):
        a = dict(
            case="coding_test",
            content="sensitive text",
            prompt=150,
            cached=75,
            tokens=32,
            elapsed=6,
            ttft=3,
            visible=4,
            tps=10.33,
            finish="stop",
            budget=None,
            correct=True,
            requested_effort=None,
        )
        b = a | dict(visible=None, ttft=1, elapsed=2, finish="length", correct=False)
        row = board.detail("plain", a, b, False)
        self.assertEqual(row["meta_effort"], "default (xhigh)")
        self.assertEqual(row["m1_effort"], "default (off)")
        self.assertEqual(row["meta_correct"], True)
        self.assertEqual(row["m1_correct"], False)
        self.assertIsNone(row["m1_visible_s"])
        self.assertIsNone(row["m1_first_to_visible_s"])
        self.assertEqual(row["meta_first_to_visible_s"], 1)
        self.assertEqual(row["meta_minus_m1_s"], 4)
        self.assertEqual(row["meta_over_m1_time"], 3)
        self.assertNotIn(a["content"], row.values())
        self.assertFalse(row["matched_token_ids"])
        with self.assertRaises(ValueError):
            board.detail("plain", a, b | dict(case="other"), True)
        with self.assertRaises(ValueError):
            board.detail("plain", a, b | dict(budget=200), True)
