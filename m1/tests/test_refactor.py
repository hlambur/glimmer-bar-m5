"""Small jobs for testing repeat renames, deletions, insertions and replacements."""

import ast
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import refactor


class Edits(unittest.TestCase):
    def test_both_versions_parse_and_no_answers_are_given_in_full(self):
        tasks = list(refactor.cases())
        self.assertTrue(6 <= len(tasks) <= 12)
        self.assertEqual(len(set(name for name, *_ in tasks)), len(tasks))
        for name, history, limit, answer in tasks:
            self.assertGreater(limit, len(refactor.w.encode(answer)))
            self.assertEqual(len(history), 1)
            message = history[0]["content"]
            self.assertNotIn(answer, message)
            self.assertNotIn("~~~", answer)
            original = message.split("~~~python\n")[-1].partition("\n~~~")[0]
            ast.parse(original)
            ast.parse(answer)
            self.assertNotEqual(original, answer)

    def test_only_a_complete_edit_counts(self):
        name, _, _, answer = next(refactor.cases())
        row = dict(content=answer + "\n", finish="stop", tools=[])
        self.assertTrue(refactor.exact(row, answer))
        self.assertFalse(refactor.exact(row | dict(finish="limit"), answer))
        self.assertFalse(refactor.exact(row | dict(content=answer + "\n#extra"), answer))
        self.assertFalse(refactor.exact(row | dict(content="\n" + answer), answer))


class FairComparison(unittest.TestCase):
    @staticmethod
    def rows():
        import hashlib
        import workload as w

        data = {}
        for name, history, limit, answer in refactor.cases():
            ids = w.encode(w.render(history))
            data[name] = dict(
                case=name,
                seed=43,
                prompt=len(ids),
                ids=hashlib.sha256(str(ids).encode()).hexdigest()[:16],
                expected=answer,
                token_budget=limit,
                content=answer,
                finish="stop",
                tools=[],
                correct=True,
                elapsed=4,
                ttft=1,
                tokens=len(w.encode(answer)),
            )
        return data

    def test_matched_source_edits(self):
        import verify

        a = self.rows()
        b = {k: (v | dict(elapsed=2, ttft=0.5)) for k, v in a.items()}
        v = verify.check_refactors(a, b)
        self.assertEqual(v["speedup"]["total_elapsed"], 2)
        self.assertEqual(v["m1"]["passed"], len(b))
        self.assertEqual(v["same_inputs"], len(b))
        key = next(iter(a))
        b[key]["ids"] = "bad"
        with self.assertRaises(ValueError):
            verify.check_refactors(a, b)

    def test_fabricated_pass_fails_replay(self):
        import verify

        a = self.rows()
        b = self.rows()
        b[next(iter(b))]["content"] += "# extra"
        with self.assertRaises(AssertionError):
            verify.check_refactors(a, b)
