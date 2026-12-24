"""Compare the unmodified Mac serve command with the local API."""

import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
os.environ["HF_HUB_OFFLINE"] = "1"
import native_jobs as jobs


class NativeJobs(unittest.TestCase):
    def test_projects_share_a_library_and_still_require_distinct_answers(self):
        turns = {k: (msgs, tags) for k, msgs, _, _, tags in jobs.cases("muse", "switch")}
        left, one = turns["a_open"]
        right, two = turns["b_open"]
        x = left[0]["content"].partition("Branch A\n")
        y = right[0]["content"].partition("Branch B\n")
        self.assertEqual(x[0], y[0])
        self.assertGreater(len(jobs.w.encode(x[0])), 8192)
        self.assertEqual(x[0].count("def route_"), 160)
        self.assertNotEqual(x[-1], y[-1])
        self.assertTrue(set(one["answers"]).isdisjoint(two["answers"]))
        for answer in one["answers"]:
            self.assertIn(answer, x[-1])
            self.assertNotIn(answer, y[-1])

    def test_elapsed_totals_separate_equal_quality_from_all_responses(self):
        from verify_jobs import paired_scores

        def sample(name, seconds, correct):
            return dict(case=name, elapsed=seconds, correct=correct)
        left = [sample("a", 10, True), sample("b", 20, True), sample("c", 1, False)]
        right = [sample("a", 8, True), sample("b", 2, False), sample("c", 11, True)]
        stats = paired_scores(left, right)
        self.assertEqual(stats["both_passed"], ["a"])
        self.assertEqual(stats["elapsed_ratio_on_successes"], 1.25)
        self.assertEqual(stats["m1_finished_sooner"], 2)
        self.assertEqual(stats["faster_and_both_passed"], 1)
        self.assertAlmostEqual(stats["median_case_ratio"], 1.25)
        self.assertIsNone(paired_scores(left[1:], right[1:])["elapsed_ratio_on_successes"])
        with self.assertRaises(ValueError):
            paired_scores(left, right[::-1])
        with self.assertRaises(ValueError):
            paired_scores(left, right[:2])

    def test_stock_command_serves_the_same_client_tasks_and_limits(self):
        for pack, n in [("project", 43), ("switch", 10), ("edits", 8), ("default", 8)]:
            a = list(jobs.cases("muse", pack, size=8192))
            b = list(jobs.cases("m1", pack, size=8192))
            self.assertEqual(len(a), n + 1)
            self.assertEqual(len(set(x[0] for x in a)), len(a))
            for (name, msgs, cap, extra, tags), (
                k,
                history,
                bound,
                other,
                labels,
            ) in zip(a, b, strict=True):
                self.assertEqual((name, msgs, cap, tags), (k, history, bound, labels))
                self.assertEqual(extra["model"], "glimmer_1_5")
                self.assertEqual(other["model"], "glimmer-1.5")
                if name == "warm":
                    continue
                if pack == "default":
                    self.assertEqual(set(extra), {"model"})
                    self.assertEqual(set(other), {"model"})
                else:
                    self.assertEqual(extra["reasoning_effort"], "low")
                    self.assertEqual(other["reasoning_effort"], "low")
                if name.startswith("long_write_"):
                    self.assertEqual(cap, 192)
                if name.startswith("edit_"):
                    self.assertGreaterEqual(cap, 384)

    def test_scores_do_not_assume_valid_or_complete_outputs(self):
        for pack in ("project", "switch", "edits"):
            for key, _, _, _, labels in jobs.cases("muse", pack, size=8192):
                row = dict(case=key, content="", tools=[], finish="length", **labels)
                got = jobs.score(row)
                if labels:
                    self.assertFalse(got["correct"])
                else:
                    self.assertNotIn("correct", got)
                if "answers" in row:
                    good = row | dict(content=" ".join(row["answers"]), finish="stop")
                    self.assertTrue(jobs.score(good)["correct"])
                if "expected" in row and "check" not in row:
                    good = row | dict(content=row["expected"], finish="stop")
                    self.assertTrue(jobs.score(good)["correct"])
                    self.assertFalse(
                        jobs.score(good | dict(content=good["content"] + "x"))[
                            "correct"
                        ]
                    )

    def test_match_meta_defaults_explicitly_with_xhigh_without_touching_the_control(
        self,
    ):
        a = list(jobs.cases("muse", "default"))
        b = list(jobs.cases("m1", "xhigh"))
        self.assertEqual(a, list(jobs.cases("muse", "xhigh")))
        for original, matched in zip(a[1:], b[1:], strict=True):
            self.assertEqual(original[:3], matched[:3])
            self.assertNotIn("reasoning_effort", original[3])
            self.assertEqual(matched[3]["reasoning_effort"], "xhigh")

    def test_template_id_mismatch_invalidates_paired_throughput(self):
        from verify_jobs import match

        row = dict(case="foo", budget=192, prompt=51, messages_sha256="client")
        obs = dict(
            case="foo",
            muse_tokens=51,
            m1_tokens=51,
            muse_sha256="same",
            m1_sha256="same",
        )
        self.assertTrue(match(row, row, obs, "edits"))
        changed = obs | dict(m1_sha256="other")
        self.assertFalse(match(row, row, changed, "default"))
        with self.assertRaises(ValueError):
            match(row, row, changed, "xhigh")
        with self.assertRaises(ValueError):
            match(row, row | dict(prompt=52), obs, "default")
        with self.assertRaises(ValueError):
            match(row, row | dict(budget=80), obs, "project")

    def test_fully_default_calls_have_no_sampling_reasoning_or_limit_options(self):
        for engine in ("muse", "m1"):
            cases = list(jobs.cases(engine, "plain"))
            self.assertEqual(len(cases), 5)
            for name, messages, cap, opts, labels in cases:
                self.assertIsNone(cap)
                self.assertEqual(list(opts), ["model"])
                body = jobs.w.chat_request(messages, cap, native="plain", extra=opts)
                self.assertEqual(
                    set(body), {"model", "messages", "stream", "stream_options"}
                )
                self.assertEqual(body["stream_options"], {"include_usage": True})
                self.assertTrue(body["stream"])
                if name != "warm":
                    self.assertIn("expected", labels)

    def test_capped_comparisons_keep_the_explicit_temperature_and_limit(self):
        _, messages, cap, opts, _ = next(jobs.cases("muse", "project"))
        body = jobs.w.chat_request(messages, cap, native="plain", extra=opts)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], cap)
        self.assertEqual(body["reasoning_effort"], "low")

    def test_plain_matched_runs_only_add_effort_on_the_challenger(self):
        stock = list(jobs.cases("muse", "plain"))
        self.assertEqual(stock, list(jobs.cases("muse", "plain-xhigh")))
        matched = list(jobs.cases("m1", "plain-xhigh"))
        for a, b in zip(stock, matched, strict=True):
            self.assertEqual(a[:3], b[:3])
            self.assertEqual(a[4], b[4])
            self.assertIsNone(a[2])
            self.assertEqual(b[3], dict(model="glimmer-1.5", reasoning_effort="xhigh"))

    def test_effort_options_compare_every_level_to_the_same_untouched_muse_requests(self):
        from verify_jobs import match

        baseline = list(jobs.cases("muse", "plain"))
        for effort in ("low", "medium", "high"):
            pack = "plain-" + effort
            self.assertEqual(baseline, list(jobs.cases("muse", pack)))
            self.assertEqual(jobs.CONTROL[pack], "plain")
            for a, b in zip(baseline, jobs.cases("m1", pack), strict=True):
                self.assertEqual(a[:3], b[:3])
                self.assertEqual(a[4], b[4])
                self.assertIsNone(b[2])
                self.assertEqual(b[3], dict(model="glimmer-1.5", reasoning_effort=effort))
            row = dict(case="foo", budget=None, prompt=51, messages_sha256="same")
            obs = dict(case="foo", muse_tokens=51, m1_tokens=51, muse_sha256="a", m1_sha256="b")
            self.assertFalse(match(row, row, obs, pack))

    @unittest.skipUnless((jobs.ROOT / ".sources/upstream/.git").exists(), "run bench/sources first")
    def test_repository_session_reads_both_sources_and_checks_edits_without_evaluation(self):
        original = list(jobs.cases("muse", "repos"))
        self.assertEqual(original, list(jobs.cases("muse", "repos-xhigh")))
        self.assertEqual(len(original), 5)
        a = list(jobs.cases("m1", "repos"))
        b = list(jobs.cases("m1", "repos-xhigh"))
        for row, direct, matched in zip(original, a, b, strict=True):
            name, messages, cap, opts, tags = row
            self.assertEqual(row[:3], direct[:3])
            self.assertEqual(row[:3], matched[:3])
            self.assertIsNone(cap)
            self.assertEqual(list(opts), ["model"])
            self.assertEqual(list(direct[3]), ["model"])
            self.assertEqual(matched[3]["reasoning_effort"], "xhigh")
            if name == "warm":
                continue
            source = messages[0]["content"]
            self.assertIn("angeris/glimmer-bar/serve.py", source)
            self.assertIn("hlambur/glimmer-bar-m5/m5/launch.py", source)
            self.assertNotIn("<|", source)
            self.assertEqual(source, original[1][1][0]["content"])
            value = tags["expected"]
            import json
            content = value if tags["check"] == "text" else json.dumps(value)
            answer = dict(case=name, content=content, finish="stop", tools=[], **tags)
            self.assertTrue(jobs.score(answer)["correct"])
            self.assertFalse(jobs.score(answer | dict(finish="length"))["correct"])
            self.assertFalse(jobs.score(answer | dict(content=content + "x"))["correct"])
