import unittest
from importlib.util import find_spec

import numpy as np

from reconstruction import harbor_map_patrol as patrol


@unittest.skipUnless(find_spec("scipy"), "robust depth alignment uses SciPy")
class StationAlignmentTests(unittest.TestCase):
    def test_pan_of_constant_world_plane_converts_camera_axis_depth(self):
        from reconstruction.lucid_station_world import pan_depth

        a = patrol.camera([1.5, 2, 0]).resized(120, 72)
        b = patrol.camera([1.5, 2, 24]).resized(120, 72)
        rgb = np.full((72, 120, 3), 100, "u1")
        za = np.full((72, 120), 5, "f4")
        z, _ = pan_depth(b, [(a, rgb, za)])
        ok = np.isfinite(z)
        self.assertGreater(ok.sum(), 1500)
        np.testing.assert_allclose((b.rays()[..., 0] * z)[ok], 5, atol=1.0e-5)
        with self.assertRaises(ValueError):
            pan_depth(patrol.camera([2, 2, 24]).resized(120, 72), [(a, rgb, za)])

    def test_fit_recovers_affine_withheld_tiles_and_handles_missing_overlap(self):
        from reconstruction.lucid_station_world import fit_depth

        _, x = np.indices((96, 144))
        raw = (3 + x / 35).astype("f4")
        correct = 1.2 * raw + 0.6
        z, rec = fit_depth(raw, correct, np.ones_like(raw, bool))
        self.assertEqual(rec["method"], "scale_shift")
        self.assertGreater(rec["audit"], 100)
        np.testing.assert_allclose(z, correct, atol=0.001)
        z, rec = fit_depth(raw, np.full_like(raw, np.nan), np.zeros_like(raw, bool))
        self.assertEqual(rec["method"], "input_gauge")
        np.testing.assert_array_equal(raw, z)

    def test_pan_alone_does_not_count_as_translated_support(self):
        from reconstruction.lucid_station_revisit import support
        from reconstruction.lucid_station_world import surface

        a = patrol.camera([0, 0, 0]).resized(96, 64)
        b = patrol.camera([0, 0, 12]).resized(96, 64)
        rgb = np.full((64, 96, 3), 100, "u1")
        z = np.full((64, 96), 5, "f4")
        layer = surface(a, rgb, z, np.ones_like(z, bool), 0)
        same, other = support(
            layer,
            0,
            [a, b],
            [{"camera": "C01"}, {"camera": "C01"}],
            [z, 5 / b.rays()[..., 0]],
            [rgb, rgb],
        )
        self.assertTrue(same.any())
        self.assertFalse(other.any())
