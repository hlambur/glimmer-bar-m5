import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import switches
import workload as w


class Switching(unittest.TestCase):
    def test_same_question_order_frozen_contexts_and_distinct_answers(self):
        # Small fixture to keep this test independent of accelerators.
        def fake(n, seed):
            keys = [w.key(i + seed) for i in (0, 10, 50)]
            return "".join(w.record(seed + i) for i in range(60)), keys

        with patch.object(w, "fixture", fake):
            cases = list(switches.cases(24))
        self.assertEqual(
            [k for k, *_ in cases],
            [
                "a_open",
                "title",
                "status",
                "label",
                "a_return",
                "b_open",
                "a_switch",
                "b_switch",
                "a_again",
                "b_again",
            ],
        )
        observations = {name: (history, keys) for name, history, keys in cases}
        a = observations["a_open"]
        b = observations["b_open"]
        self.assertNotEqual(a, b)
        self.assertFalse(set(a[1]) & set(b[1]))
        for key in ("a_return", "a_switch", "b_switch", "a_again", "b_again"):
            base = a if key.startswith("a") else b
            messages, answers = observations[key]
            self.assertEqual(messages[0], base[0][0])
            self.assertEqual(messages[1], w.reply(" ".join(base[1])))
            self.assertTrue(all(k in messages[0]["content"] for k in answers))
            self.assertTrue(set(answers).isdisjoint(base[1]))
            self.assertTrue(all(k not in messages[-1]["content"] for k in answers))

    def test_correctness_requires_all_answers_exact_and_in_order(self):
        with (
            patch.object(switches, "cases", return_value=[("a_open", [], ["AAA", "BBB"])]),
            patch.object(w, "measure", return_value=dict(content="BBB AAA")),
        ):
            rows = []
            switches.run(123, "llama", 5, rows.append)
            self.assertEqual(rows[0]["hits"], 2)
            self.assertFalse(rows[0]["correct"])
