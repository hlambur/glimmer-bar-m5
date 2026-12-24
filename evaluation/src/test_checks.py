"""Checks of the scoring and aggregation rules. No model is run and no code candidate is executed."""

import unittest

from scores import all_pairs, compare
from recordings import canonical_calls, payload_hash
from grade import extract
from js_grade import apply
from native import call_args
from repair import feedback


def record(m, b, t=3):
    def side(x, n):
        return {
            "d": {"content": str(int(x))},
            "g": {"outcome": "pass" if x else "base/Mismatch"},
            "pass_all": bool(x),
            "base": bool(x),
            "seconds": n,
            "tokens": 3,
        }

    return dict(group="control", meta=side(m, t), bar=side(b, 1))


def request(engine, outcome="pass", *, suite="primary", step="answer", seconds=2):
    return dict(
        suite=suite,
        task="Test/1",
        engine=engine,
        step=step,
        group="Test",
        seconds=seconds,
        ttft=0.1,
        cached=0,
        tokens=2,
        prompt=25,
        outcome=outcome,
        order=0,
        batch=0,
        source_positions="",
        input_sha256="input",
        output_sha256="output",
    )


class TestStudy(unittest.TestCase):
    def test_pairs(self):
        s = compare(
            [record(1, 0)] * 2
            + [record(0, 1)] * 6
            + [record(1, 1)] * 61
            + [record(0, 0)] * 31
        )
        self.assertEqual(
            (s["both"], s["neither"], s["bar_only"], s["meta_only"]), (61, 31, 6, 2)
        )
        self.assertEqual(s["delta_pp"], 4)
        self.assertEqual(s["paired_p"], (1 + 8 + 28) * 2 / 256)
        self.assertEqual(s["meta"]["solved"], 63)
        self.assertEqual(s["bar"]["solved"], 67)
        self.assertEqual(s["meta"]["correct_per_hour"], 756)
        self.assertAlmostEqual(s["productivity_ratio"], 3 * 67 / 63)
        self.assertTrue(s["ci_pp"][0] < 4 < s["ci_pp"][1])
        self.assertEqual(s["identical"], 92)
        self.assertEqual(s["both_ratio"], 3)

    def test_controls_only(self):
        s = compare([record(1, 1), record(0, 0)])
        self.assertEqual((s["paired_p"], s["delta_pp"], s["ci_pp"]), (1, 0, None))

    def test_count_cost_on_failure(self):
        s = compare([record(1, 1), record(0, 0, t=99)])
        self.assertEqual(s["time_ratio"], 51)
        self.assertEqual(s["both_ratio"], 3)
        self.assertEqual(s["meta"]["seconds_per_correct"], 102)

    def test_reject_unpaired_or_different_inputs(self):
        m, b = request("meta"), request("bar")
        for invalid in (
            [m],
            [m, b, b],
            [m, dict(b, input_sha256="other")],
            [m, dict(b, prompt=26)],
            [m, dict(b, seconds=float("nan"))],
        ):
            with self.assertRaises(ValueError):
                all_pairs(invalid)

    def test_public_retry_rule_and_cost(self):
        first = [request("meta", "base/Mismatch"), request("bar", "plus/Mismatch")]
        rows = first + [request("meta", suite="repair", seconds=3)]
        paired = all_pairs(rows)
        self.assertFalse(paired["primary"][0]["meta"]["pass_all"])
        repaired = paired["after"][0]
        self.assertTrue(repaired["meta"]["pass_all"])
        self.assertEqual(repaired["meta"]["seconds"], 5)
        self.assertEqual(repaired["meta"]["requests"], 2)
        self.assertFalse(repaired["bar"]["pass_all"])
        self.assertEqual(repaired["bar"]["seconds"], 2)
        with self.assertRaisesRegex(ValueError, "feedback eligibility"):
            all_pairs(rows + [request("bar", suite="repair")])

    def test_ticket_rechecks_without_an_extra_model_call(self):
        paired = all_pairs(
            [
                dict(request("meta", suite="fix"), expanded="plus/Mismatch"),
                dict(
                    request("bar", "plus/Mismatch", suite="fix"),
                    expanded="plus/Mismatch",
                ),
                request("bar", suite="fixrepair"),
            ]
        )
        self.assertTrue(paired["fix"][0]["meta"]["pass_all"])
        final = paired["fix_after"][0]
        self.assertFalse(final["meta"]["pass_all"])
        self.assertTrue(final["bar"]["pass_all"])
        self.assertEqual((final["meta"]["requests"], final["bar"]["requests"]), (1, 2))

    def test_native_step_cost_and_read_failure(self):
        rows = [
            request("meta", suite="agent", step="read"),
            request("meta", suite="agent", step="edit", seconds=3),
            request("bar", "Path", suite="agent", step="read"),
        ]
        paired = all_pairs(rows)["agent"]
        stats = compare(paired, ci=False)
        self.assertEqual((stats["n"], stats["meta_only"]), (1, 1))
        self.assertEqual((stats["meta"]["seconds"], stats["bar"]["seconds"]), (5, 2))
        with self.assertRaisesRegex(ValueError, "Unexpected edit"):
            all_pairs(rows + [request("bar", suite="agent", step="edit")])

    def test_blocks(self):
        def take(text, end="stop"):
            return extract(dict(content=text, finish=end, tokens=10, budget=20))

        f = chr(96) * 3
        self.assertEqual(
            take(f + "python\ndef x():pass\n" + f), ("def x():pass\n", "fenced")
        )
        self.assertEqual(take("def x():pass")[1], "bare")
        self.assertEqual(take("ok", "limit")[1], "Length")
        self.assertEqual(take("ok", "length")[1], "Length")
        self.assertEqual(take(f + "python\nx")[1], "Fence")
        self.assertEqual(
            take(f + "py\n1\n" + f + "\n" + f + "py\n2\n" + f)[0].strip(), "1"
        )
        self.assertEqual(take("")[1], "Empty")

    def test_json(self):
        def change(text):
            return apply("aab", dict(content=text, finish="stop"))

        self.assertEqual(change('{"old":"b","new":"z"}'), ("aaz", None))
        self.assertEqual(change('{"old":"a","new":"z"}')[1], "ExactMatch")
        self.assertEqual(change('{"old":"r","new":"z"}')[1], "ExactMatch")
        self.assertEqual(change('{"old":"b","old":"b","new":"z"}')[1], "JSON")
        self.assertEqual(change('{"old":"b","new":12}')[1], "Schema")

    def test_native(self):
        spec = dict(filename="src/a.js")
        turn = dict(
            finish="tool_calls",
            tools=[
                {
                    "index": 0,
                    "function": {"name": "read_file", "arguments": '{"path":'},
                },
                {"index": 0, "function": {"arguments": '"src/a.js"}'}},
            ],
        )
        self.assertEqual(call_args(turn, "read", spec), ({"path": "src/a.js"}, None))
        merged = canonical_calls(turn["tools"])
        self.assertEqual(len(merged), 1)
        self.assertEqual(
            call_args(dict(turn, tools=merged), "read", spec),
            call_args(turn, "read", spec),
        )
        self.assertEqual(payload_hash(merged), payload_hash(canonical_calls(merged)))
        self.assertEqual(call_args(turn, "read", dict(filename="src/b.js"))[1], "Path")
        turn["tools"][1]["index"] = 1
        self.assertEqual(call_args(turn, "read", spec)[1], "Multiple")

    def test_feedback(self):
        x = feedback(
            dict(
                stage="compare",
                kind="Mismatch",
                input="[3]",
                expected="4",
                actual="5",
                plus="private",
            )
        )
        self.assertTrue("[3]" in x and "4" in x and "5" in x)
        self.assertNotIn("private", x)


if __name__ == "__main__":
    unittest.main()
