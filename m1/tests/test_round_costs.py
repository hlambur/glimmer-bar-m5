"""Calibrate proposal widths using a separate timing model, never answer quality."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/experiments"))
import round_costs as costs


class Fit(unittest.TestCase):
    def test_fit_uses_medians_so_one_compiler_stall_does_not_distort_it(self):
        trials = [
            dict(depth=d, width=w, branch=True, total=[90 + d * w * 36 / 1e6] * 4 + [999])
            for d in (65536, 130560, 258048)
            for w in (4, 6, 8)
        ]
        # Independent of other paths and depths that do not use the scheduler.
        trials.extend(
            [
                dict(depth=8192, width=8, branch=True, total=[1]),
                dict(depth=130560, width=8, branch=False, total=[12]),
            ]
        )
        fit = costs.fit(trials)
        self.assertAlmostEqual(fit["base_ms"], 90)
        self.assertAlmostEqual(fit["row_ns"], 36)
        self.assertLess(fit["max_error_ms"], 0.0001)

    def test_invalid_slopes_cannot_be_used_by_the_scheduler(self):
        bad = [dict(depth=258048, width=w, branch=True, total=[110 - w]) for w in (4, 6, 8)]
        with self.assertRaises(ValueError):
            costs.fit(bad)
        with self.assertRaises(ValueError):
            costs.fit(bad[:1])

    def test_candidate_trees_and_chains_have_only_valid_ancestors(self):
        for w in (2, 3, 4, 6, 8, 16):
            chain = costs.paths(w, False)
            self.assertEqual(chain, [list(range(i + 1)) for i in range(w)])
            tree = costs.paths(w, True)
            for i, path in enumerate(tree):
                self.assertEqual(path[0], 0)
                self.assertEqual(path[-1], i)
                if i:
                    self.assertEqual(path[:-1], tree[path[-2]])
            if w >= 3:
                self.assertLess(len(tree[-1]), w)
