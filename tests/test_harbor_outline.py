import unittest

import numpy as np

from reconstruction.harbor_learned_preview import read
from reconstruction.harbor_outline_world import ground_scale, outline, projected_layout
from reconstruction.harbor_third_view import PLAN
from reconstruction.town_geometry import camera_at


class HarborOutlineTests(unittest.TestCase):
    def test_condition_uses_footprints_independently_of_height_and_material(self):
        plan = read(PLAN)
        layout = outline(plan)
        cam = camera_at(*plan["anchors"][0][1:])
        original = projected_layout(layout, cam, regions=True)
        for building in plan["map"]["buildings"]:
            building["height_m"] = 1000
            building["rgb"] = [1, 2, 3]
        self.assertEqual(layout, outline(plan))
        for key, values in projected_layout(outline(plan), cam, regions=True).items():
            np.testing.assert_equal(values, original[key])
            self.assertEqual(values.shape, (36, 64))
            self.assertGreater(np.ptp(values), 0.1)
        empty = projected_layout({**layout, "buildings": []}, cam, regions=True)
        self.assertFalse(empty["buildings"].any())

    def test_eye_height_recovers_a_single_metric_scale(self):
        cam = camera_at(2.6, 0.52, 75, size=(192, 108))
        down = -cam.rays()[..., 1]
        raw = np.divide(0.5, down, out=np.full(down.shape, np.nan), where=down > 0.05)
        scale, info = ground_scale(cam, raw)
        self.assertGreater(info["samples"], 0)
        self.assertAlmostEqual(scale, 3.0, places=5)
