"""The assistant can change how many guesses are checked, never who checks them."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import glimmer as g


class Costs(unittest.TestCase):
    def test_last_round_keeps_alternate_tokens_that_still_fit(self):
        ids = [20, 21, 22, 23, 24, 25]
        branches = [[0], [0, 1], [0, 1, 2], [0, 3], [0, 3, 4], [0, 5]]
        self.assertEqual(
            g.limit_tree(ids, branches, 2), ([20, 21, 23, 25], [[0], [0, 1], [0, 2], [0, 3]])
        )
        self.assertEqual(g.limit_tree(ids, branches, 4), (ids, branches))
        self.assertEqual(g.limit_tree(ids, branches, 1), ([20], [[0]]))
        self.assertEqual(g.limit_tree(ids, g.COPY_PATHS[:6], 2), (ids[:2], g.COPY_PATHS[:2]))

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

    def test_m1_profile_only_buys_four_or_eight_verification_rows(self):
        import json
        import os
        from pathlib import Path

        settings = json.loads((Path(__file__).resolve().parents[1] / "profiles.json").read_text())
        cfg = settings["default"]
        with patch.dict(os.environ, {k: str(v) for k, v in cfg.items()}):
            menu = g.adaptive_widths()
            self.assertEqual(menu, (4, 8))
        with patch.multiple(
            g,
            AUTO_WIDTHS=menu,
            AUTO_MS=cfg["BAR_AUTO_MS"],
            ROW_NS=cfg["BAR_ROW_NS"],
            AUTO_AT=cfg["BAR_AUTO_AT"],
            TREE_COST={},
        ):
            self.assertFalse(g.verification_costs(65535))
            costs = g.verification_costs(258048)
            self.assertEqual(list(costs), [4, 8])
            # Measured cost ratio 166.99 / 134.50 on the M1 Max.
            self.assertAlmostEqual(costs[8] / costs[4], 166.99 / 134.5, delta=0.02)
        for bad in ["", "0,8", "4,5,8", "8,4", "4,4,8", "4,16"]:
            with patch.dict(os.environ, BAR_AUTO_WIDTHS=bad), self.assertRaises(ValueError):
                g.adaptive_widths()
