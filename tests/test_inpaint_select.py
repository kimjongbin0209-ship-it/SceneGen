import unittest

import numpy as np

from reconstruction.inpaint_select import agreement, select


def scene(h=96, w=128):
    y, x = np.mgrid[:h, :w]
    known = (2.0 + 0.01 * x + 0.004 * y).astype(np.float32)  # a slanted wall
    keep = np.ones((h, w), bool)
    keep[30:70, 40:90] = False
    return known, keep


class SelectTest(unittest.TestCase):
    def test_consistent_candidate_wins(self):
        known, keep = scene()
        consistent = 0.5 * known + 0.2  # same surface up to scale and offset
        warped = consistent.copy()
        warped[:, :64] *= 1.25  # content that bends the left half of the depth map
        index, scores = select([warped, consistent], known, keep)
        self.assertEqual(index, 1)
        self.assertLess(scores[1], 1e-3)
        self.assertGreater(scores[0], 0.02)

    def test_uncalibratable_candidate_scores_inf(self):
        known, keep = scene()
        index, scores = select([np.zeros_like(known), 0.5 * known], known, keep)
        self.assertEqual(index, 1)
        self.assertEqual(scores[0], float("inf"))
        self.assertLess(agreement(0.5 * known, known, keep), 1e-3)


if __name__ == "__main__":
    unittest.main()
