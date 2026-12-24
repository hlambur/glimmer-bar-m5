"""Direct benchmark token equivalence and separate native chat requests."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "runtime"), str(root / "bench")]
import chat
import workload as w


class Transport(unittest.TestCase):
    def test_exact_rendered_text_matches_the_production_model(self):
        source, answers = w.fixture(258048, 13)
        first = [w.user(source)]
        base = first + [w.reply(" ".join(answers))]
        for history in (
            first,
            base + [w.user(w.FOLLOW)],
            [w.user("def 函数(a):\n    return '<|eot|>' + a")],
        ):
            prompt, recipient, tools = chat.prompt(chat.Chat(messages=history), None)
            self.assertFalse(tools)
            self.assertEqual(recipient, "user")
            self.assertEqual(prompt, w.render(history))
            self.assertEqual(w.encode(prompt), w.encode(w.render(history)))

    def test_short_followup_does_not_depend_on_retrieval_accuracy(self):
        sent = []

        def measure(port, engine, messages, cap, **kw):
            sent.append(messages[:])
            return dict(content="wrong value")

        with patch.object(w, "measure", measure):
            rows = []
            w.run(1, "llama", "mixed", 22, rows.append)
        self.assertFalse(rows[0]["correct"])
        self.assertEqual(sent[1][1], w.reply(" ".join(rows[0]["answers"])))
        self.assertEqual(sent[1][-1], w.user(w.FOLLOW))
