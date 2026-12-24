from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import native_compare as comp


class Schedule(unittest.TestCase):
    def test_effort_sweep_reuses_one_stock_run_and_does_not_duplicate_plain_in_all(self):
        self.assertEqual(comp.arguments(["efforts"]).suite, "efforts")
        self.assertEqual(
            [(j.pack, j.engine) for j in comp.plan("efforts")],
            [("plain", "muse"), ("plain", "m1"), ("plain-low", "m1"),
             ("plain-medium", "m1"), ("plain-high", "m1"), ("plain-xhigh", "m1")],
        )
        self.assertNotIn("plain", comp.ALL)
        self.assertIn("efforts", comp.ALL)
        self.assertNotIn("quick", comp.ALL)

    def test_no_arguments_means_unmodified_generation_settings(self):
        import native_jobs

        suite = comp.arguments([]).suite
        self.assertEqual(suite, "plain")
        tasks = list(comp.plan(suite))
        self.assertEqual([task.engine for task in tasks], ["muse", "m1", "m1"])
        for job in tasks[:2]:
            for _, _, cap, extra, _ in native_jobs.cases(job.engine, job.pack):
                self.assertIsNone(cap)
                self.assertEqual(set(extra), {"model"})
        self.assertEqual(tasks[-1].pack, "plain-xhigh")
        self.assertEqual(comp.arguments(["default"]).suite, "default")

    def test_console_explains_ratio_and_reports_a_failed_answer(self):
        control = dict(elapsed=10, scored=4, passed=4)
        candidate = dict(elapsed=5, scored=4, passed=3)
        group = dict(muse=control, m1=candidate, elapsed_ratio=2.0, matched_inputs=False)
        output = comp.headline("session", group)
        self.assertIn("Meta 10.00s 4/4 correct", output)
        self.assertIn("M1 5.00s 3/4 correct", output)
        self.assertIn("Meta time / M1 time = 2.00", output)
        self.assertIn("different reasoning", output)
        self.assertIn("matched input", comp.headline("session", group | dict(matched_inputs=True)))

    def test_every_workload_has_exactly_one_unmodified_meta_control(self):
        for suite in comp.SUITES:
            jobs = list(comp.plan(suite))
            self.assertEqual(jobs[0].engine, "muse")
            self.assertEqual([j.engine for j in jobs].count("muse"), 1)
            self.assertTrue(all(j.engine == "m1" for j in jobs[1:]))
            self.assertTrue(all("--options" not in j.command("x") for j in jobs))
            self.assertTrue(all("muse-256k" not in j.command("x") for j in jobs))
            self.assertTrue(all(j.depth == jobs[0].depth for j in jobs))
            if suite == "efforts":
                self.assertEqual(len(jobs), 6)
            elif suite in {"default", "plain", "repos"}:
                self.assertEqual(
                    [j.pack for j in jobs],
                    [suite, suite, "xhigh" if suite == "default" else suite + "-xhigh"],
                )
            else:
                self.assertEqual(len(jobs), 2)

    def test_endpoint_and_base_path_are_local(self):
        for value in ("", ".", "..", "-x", "../escaped", "/tmp/tmp", "here/there"):
            with self.assertRaises(ValueError):
                comp.output(value)
        self.assertEqual(comp.output("trial-7").name, "trial-7")
