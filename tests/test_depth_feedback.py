import unittest
from dataclasses import replace

import numpy as np

from reconstruction.harbor_depth_feedback import aligned_depths
from reconstruction.town_memory import Projection


class DepthFeedbackTest(unittest.TestCase):
    def test_inverse_depth_fit_and_withheld_blocks(self):
        y, x = np.indices((144, 192))
        raw = (2.0 + 0.008 * x + 0.002 * y).astype(np.float32)
        expected = 1.0 / (1.4 / raw + 0.08)
        rgb = np.full((*raw.shape, 3), 64, np.uint8)
        edit = (x > 80) & (x < 100)
        obs = Projection(rgb, expected, np.ones_like(raw), ~edit)
        first, stats = aligned_depths(raw, rgb, obs, edit)
        self.assertGreater(stats["heldout_rays"], 40)
        np.testing.assert_allclose(first["disparity"][:, 85:95], expected[:, 85:95], rtol=1e-5)
        withheld = (x // 24 + 2 * (y // 24)) % 5 == 0
        perturbed = replace(obs, depth=np.where(edit | withheld, 10.0, expected))
        second, _ = aligned_depths(raw, rgb, perturbed, edit)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])


if __name__ == "__main__":
    unittest.main()
