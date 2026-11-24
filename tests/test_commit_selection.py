import importlib.util
import unittest

import numpy as np

from reconstruction.hypersim_commit_context import context
from reconstruction.town_geometry import camera_at


class ProjectionEvidenceTests(unittest.TestCase):
    def test_side_depths_keep_direction_and_source_edge_support(self):
        cam = camera_at(0, 0, 0).resized(64, 48)
        plane = np.full((48, 64), 3.0, np.float32)
        source = plane.copy()
        source[24, 35] = 6.0
        v = context([cam] * 4, source, [plane, plane * 4], np.array([24]), np.array([32]), np.array([6.0]))
        self.assertAlmostEqual(float(v[0, 0]), 0, places=3)
        np.testing.assert_allclose(v[0, -2:], [np.log(2), -np.log(2)], atol=0.001)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the PyTorch training environment")
class SelectorTests(unittest.TestCase):
    def test_old_arm_replays_and_invalid_rays_remain_unselected(self):
        import torch

        from reconstruction import hypersim_commit_learning as learning
        from reconstruction import hypersim_layered_fusion as previous

        torch.manual_seed(15)
        shape = (4, len(previous.SCALES) + 8)
        f = np.zeros((*shape, 21), np.float16)
        f[..., 9] = 1
        f[..., 8] = 0.3
        d = {
            "features": f,
            "depth": np.tile(np.linspace(2, 9, shape[1], dtype=np.float32), (4, 1)),
            "allowed": np.ones(shape, bool),
            "fixed": np.full((4, 2), np.nan, np.float32),
        }
        d["allowed"][0] = False
        d["allowed"][1, 0] = False
        old = previous.network().eval()
        ref = previous.predict(d, old, "surface")
        zero = np.zeros((*shape, 8), np.float16)
        rank = learning.module(learning.N_INPUT, 1)
        commit = learning.module(learning.N_INPUT + 7, 2)
        preds = learning.predict(d, zero, old, rank, commit, anchored=True)
        for actual, expected in zip(preds["old_old"][:4], ref, strict=True):
            np.testing.assert_allclose(actual, expected)
        for z, quality, risk, idx, valid in preds.values():
            self.assertFalse(valid[0])
            self.assertEqual(quality[0], -np.inf)
            self.assertNotEqual(idx[1], 0)
