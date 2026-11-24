import unittest
from dataclasses import replace

import numpy as np

from reconstruction.hypersim_local_stereo import local_field
from reconstruction.hypersim_shared_eval import blend
from reconstruction.hypersim_surface_context import project_observations
from reconstruction.hypersim_visibility import camera
from reconstruction.hypersim_wall_envelope import clearances
from reconstruction.town_memory import Projection


class SharedSurfaceTests(unittest.TestCase):
    def test_no_metric_or_distinctive_stereo_anchors_leaves_raw_scale(self):
        raw = np.full((24, 24), 2.5, np.float32)
        empty = np.zeros(raw.shape, bool)
        obs = Projection(None, np.full_like(raw, 7), None, empty)
        match = (np.ones_like(raw), empty, None, np.ones_like(raw), np.ones_like(raw))
        depth, scale, support = local_field(raw, (obs, ~empty, None), match)
        np.testing.assert_array_equal(raw, depth)
        np.testing.assert_array_equal(scale, 1)
        np.testing.assert_array_equal(support, 0)

    def test_independent_reference_depth_and_source_clearance_use_camera_units(self):
        k = np.array([[20.0, 0, 7.5], [0, 20.0, 7.5], [0, 0, 1.0]])
        cam = replace(camera(k, np.eye(4)), width=16, height=16)
        rgb = np.zeros((16, 16, 3), np.uint8)
        z = np.full((16, 16), 4.0, np.float32)
        depth, _, dist = project_observations(cam, cam, z, rgb)
        np.testing.assert_allclose(depth, 4.0)
        np.testing.assert_allclose(dist, 0.0)
        t = {"s": cam, "a": cam, "sz": z, "src_rgb": rgb}
        # The same proposed point clears the measured surface but lies inside
        # the larger trained uncertainty envelope.
        table = np.tile(np.log([1.0, 1.10, 1.20]), (48, 1))
        margin = clearances(t, np.full_like(z, 4.2), table)
        self.assertTrue((margin[..., 0] > 0).all())
        self.assertTrue((margin[..., 1:] < 0).all())

    def test_no_fusion_for_unshared_or_wall_risk_vetoed_ray(self):
        p = {"shared": 0.5, "risk": 0.4, "local_first": True, "envelope": 0}
        d = {
            "visible": np.array([0.2, 0.8, 0.8]),
            "parent": np.array([4.0, 4.0, 4.0]),
            "local": np.array([5.0, 5.0, 5.0]),
        }
        for arm in ("parent", "local"):
            d[arm + "_risk"] = np.array([0.0, 0.95, 0.0])
            d[arm + "_envelope"] = np.ones((3, 1))
        np.testing.assert_allclose(blend(d, p, "final"), [np.nan, np.nan, 5.0], equal_nan=True)
