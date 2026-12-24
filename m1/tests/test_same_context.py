"""Refuse unequal prompts in the fully paired smaller-context trial."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import same_context as sc
import workload as w


class SameContext(unittest.TestCase):
    def test_shared_branches_and_fresh_keys(self):
        size = 65536
        rows = list(sc.cases(size, 13))
        self.assertEqual(len(rows), 42)
        self.assertEqual(len(set(name for name, *_ in rows)), len(rows))
        name, prompt, limit, attrs = rows[0]
        self.assertEqual(name, "fresh")
        base = prompt + [w.reply(" ".join(attrs["answers"]))]
        self.assertTrue(abs(len(w.encode(w.render(prompt))) - size) <= 2)
        self.assertEqual(rows[1][0], "follow")
        self.assertEqual(rows[1][2], 128)
        for name, history, cap, info in rows[1:]:
            self.assertEqual(history[:2], base)
            self.assertTrue(32 <= cap <= 640)
        keys = [key for name, _, _, info in rows if "lookup" in name for key in info["answers"]]
        self.assertEqual(len(set(keys)), 12)
        self.assertFalse(set(keys) & set(attrs["answers"]))
        self.assertEqual(sum(name.startswith("edit_") for name, *_ in rows), 24)
        self.assertEqual(sum(name.startswith("coding_") for name, *_ in rows), 4)
