import sys
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/experiments"))
import wide_replay as replay
import tree_fit


class WideReplay(unittest.TestCase):
    def test_narrow_replay_can_read_a_combined_archive(self):
        records = {}
        for task in range(6):
            records[f"t{task}"] = np.arange(19)
            for prefix, columns in (("", 7), ("wide_", 15)):
                records[f"{prefix}c{task}"] = np.zeros((19, columns, 16), dtype=int)
                records[f"{prefix}s{task}"] = np.zeros((19, columns, 16, 16), dtype="f")
        with TemporaryDirectory() as td:
            path = Path(td) / "proposals.npz"
            np.savez(path, **records)
            tok, ids, scores, split = tree_fit.load(path)
            self.assertEqual(tok.shape, (72, 7))
            self.assertEqual(ids.shape, (72, 7, 16))
            self.assertEqual(scores.shape, (72, 7, 16, 16))
            self.assertEqual(set(split), set(range(6)))
            self.assertEqual(len(list(replay.inspect_trace(path))), 6)

    def test_expansion_of_sixteen_high_confidence_nodes(self):
        for width in (8, 16):
            labels = np.zeros((5, width - 1), dtype=int)
            labels[2, 4] = 15
            top = np.tile(np.arange(16), (5, width - 1, 1))
            scores = np.full((5, width - 1, 16, 16), -80, dtype="f")
            scores[:, :, :, 0] = 40
            probs = tree_fit.distribution(scores, 1.5, 1.5, 0.0, 0.0)
            count, reach, chains = tree_fit.paths(labels, top, probs, chains=True)
            self.assertEqual(count.shape, (5, width))
            self.assertEqual(count[1, -1], width)
            self.assertEqual(count[2, -1], 5)
            self.assertTrue(chains.all())
            np.testing.assert_allclose(reach[1], np.arange(1, width + 1))

    def test_wide_pass_pays_for_extra_draft_even_after_short_verification(self):
        table = {(8, False): 100, (8, True): 107, (16, False): 170, (16, True): 182}
        estimate = np.tile(np.arange(1, 17), (5, 1))
        chain = np.ones(estimate.shape, dtype=bool)
        choice, duration = replay.decide(estimate, chain, table, 10)
        self.assertTrue(np.all(choice == 16))
        self.assertTrue(np.all(duration == 170))
        estimate[:, 8:] = 8
        choice, duration = replay.decide(estimate, chain, table, 10)
        self.assertTrue(np.all(choice == 8))
        self.assertTrue(np.all(duration == 110))
        chain[:, 7:] = False
        choice, duration = replay.decide(estimate, chain, table, 10)
        self.assertTrue(np.all(duration == 117))

    def test_gate_uses_only_the_previous_acceptance(self):
        steps0 = np.full(32, 8)
        steps0[0] = 1
        costs0 = np.full(32, 100.0)
        steps1 = np.full(32, 16)
        costs1 = np.full(32, 175.0)
        work, extra = replay.walk((steps0, costs0), (steps1, costs1), 8, starts=1)
        # 1, 8, 16 and the final 16-token step. The traces retain the
        # unscored tail so the final decision still has enough actual tokens.
        self.assertAlmostEqual(work, 550 / 41)
        self.assertEqual(extra, 2)
        _, extra = replay.walk((steps0, costs0), (steps1, costs1), 17, starts=1)
        self.assertEqual(extra, 0)
