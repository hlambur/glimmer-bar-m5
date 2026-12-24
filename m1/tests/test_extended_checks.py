"""A roundtrip re-render of the long requests with synthetic fixtures only."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import workload as w
import source_edits


class SecondaryChecks(unittest.TestCase):
    def test_vanilla_eos_is_a_stop_but_limit_is_not(self):
        expect = "def f():\n    return None"
        row = dict(tools=[], finish="eos", content=expect)
        self.assertTrue(source_edits.exact(row, expect))
        self.assertFalse(source_edits.exact(row | dict(finish="limit"), expect))

    def test_frozen_secondary_prompts_match_the_saved_checkpoint(self):
        import branch_checks as b

        def saved(file):
            return [json.loads(line) for line in (ROOT / "results" / file).read_text().splitlines()]

        main = saved("m1-256k.jsonl")
        frozen = main[16:-3] + saved("source-edits.jsonl") + saved("installed-correction.jsonl")
        self.assertEqual(len(frozen), 56)
        original = main[1]["content"]
        for old, (name, messages, limit, attrs) in zip(frozen, b.questions(13, original), strict=True):
            self.assertEqual(name, old["case"])
            self.assertTrue(all(old[k] == v for k, v in attrs.items()))
            self.assertGreaterEqual(limit, old["tokens"])
            ids = w.encode(w.render(messages))
            self.assertEqual(old["ids"], hashlib.sha256(str(ids).encode()).hexdigest()[:16])
            self.assertEqual(old["correct"], b.correct(old))

    def test_deadline_never_produces_a_fake_response_time(self):
        import branch_checks as b

        received = []
        with (
            patch.object(w, "measure", side_effect=TimeoutError),
            patch.object(b, "revisions", return_value=[("tail", [], ["ABC"], 2048, 150)]),
        ):
            with self.assertLogs(level="WARNING"):
                b.revise(1, 13, received.append)
        self.assertFalse(received)
