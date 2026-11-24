import unittest
from dataclasses import replace

import numpy as np

from reconstruction.gaussian_cpu import render
from reconstruction.gaussian_wall_evidence import WallEvidence
from reconstruction.geometry import initialize
from reconstruction.harbor_preview_fusion import compare
from reconstruction.town_geometry import camera_at


class WallInterventionTests(unittest.TestCase):
    def test_counterfactual_matches_insertion_for_both_renderer_depth_branches(self):
        cam = camera_at(0, 0, 58, size=(32, 24))
        yy, xx = np.indices((cam.height, cam.width))
        z = np.where(xx < cam.width // 2, 3.0, 7.0).astype("f4")
        color = np.broadcast_to(np.array([115, 142, 167], np.uint8), (*z.shape, 3))
        surface = initialize(cam, color, z, 2, 1)
        # Sparse support across an edge exercises the weighted mean and opacity median.
        base = replace(surface, opacity=np.where((np.arange(len(surface)) % 16) < 8, 0.20, 0.76).astype("f4"))
        add = initialize(cam, color, np.where(yy % 5 == 1, np.where(xx % 5 < 2, 1.5, 10.0), np.nan), 1, 8)
        ids = np.linspace(0, len(add) - 1, 37, dtype=int)
        layer = add.take(ids)
        measured = WallEvidence(layer)
        before = measured.measure(base, cam, truth=z)
        self.assertTrue(np.any(before.supported & (before.alpha < 0.5)))
        self.assertTrue(np.any(before.alpha >= 0.5))
        for j in range(len(layer)):
            result = render(base.append(layer.take([j])), cam)
            self.assertEqual(measured.single[j], compare(before, result)["new_foreground"] > 0)
            threshold = z - np.maximum(0.05, 0.025 * z)
            self.assertEqual(
                measured.gt_wall[j],
                np.any(before.supported & (before.depth >= threshold) & (result.depth < threshold)),
            )
        self.assertTrue(measured.single.any() and (~measured.single).any())
