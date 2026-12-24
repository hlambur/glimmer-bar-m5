"""The assistant can change how many guesses are checked, never who checks them."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer as g


class Costs(unittest.TestCase):
    def test_short_history_uses_fewer_partitions(self):
        self.assertTrue(hasattr(g, "attention_parts"))
        with patch.object(g, "BRANCH_PARTS", 64):
            self.assertEqual(g.attention_parts(16384), 32)
            self.assertEqual(g.attention_parts(65536), 64)
            self.assertEqual(g.attention_parts(258048), 64)
        with patch.object(g, "BRANCH_PARTS", 16):
            self.assertEqual(g.attention_parts(8192), 16)

    def test_cost_grows_with_depth_only_for_long_prompts(self):
        self.assertTrue(hasattr(g, "verification_costs"))
        with patch.multiple(g, TREE_COST={}, AUTO_AT=65536, AUTO_MS=100.0, ROW_NS=39.0):
            self.assertFalse(g.verification_costs(65535))
            costs = g.verification_costs(258048)
            self.assertEqual(list(costs), [4, 6, 8])
            for rows in costs:
                self.assertAlmostEqual(costs[rows], 100 + 0.000039 * 258048 * rows)
                self.assertLess(g.verification_costs(130560)[rows], costs[rows])

    def test_experiments_can_override_the_cost_schedule(self):
        self.assertTrue(hasattr(g, "verification_costs"))
        with patch.multiple(g, TREE_COST={4: 131, 8: 170}, AUTO_AT=65536, AUTO_MS=100.0):
            self.assertEqual(g.verification_costs(258048), {4: 131, 8: 170})
        with patch.multiple(g, TREE_COST={}, AUTO_MS=0):
            self.assertFalse(g.verification_costs(258048))
