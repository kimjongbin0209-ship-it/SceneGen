import unittest
from importlib.util import find_spec

import numpy as np

from reconstruction import lucid_map as design
from reconstruction import lucid_map_first as refs
from reconstruction import lucid_reference_fusion as fusion
from reconstruction import lucid_world as world
from reconstruction.town_memory import Projection


class LucidTests(unittest.TestCase):
    def test_same_location_pan_transports_pixels_without_depth(self):
        cam = world.patrol.camera((2, 1, 7)).resized(64, 36)
        y, x = np.indices((36, 64))
        rgb = np.stack((x, y, x + y), axis=-1).astype("u1")
        first = refs.rotate([], cam)
        self.assertFalse(first.supported.any())
        fixed = refs.rotate([(cam, rgb)], cam)
        self.assertTrue(fixed.supported[3:-3, 3:-3].all())
        np.testing.assert_array_equal(fixed.rgb[fixed.supported], rgb[fixed.supported])
        self.assertFalse(fixed.depth.any())
        moved = world.patrol.camera((2.5, 1, 7)).resized(64, 36)
        with self.assertRaises(ValueError):
            refs.rotate([(cam, rgb)], moved)

    def test_translated_features_must_triangulate_on_both_camera_rays(self):
        a = world.patrol.camera((0, 0, 0))
        b = world.patrol.camera((0, 1, 4))
        xyz = np.array([[6, 1.5, 0], [7, 2, 1]], float)
        uv, za = a.project(xyz)
        vv, zb = b.project(xyz)
        good, ta, tb = fusion.feature_depths(a, b, uv, vv)
        self.assertTrue(good.all())
        np.testing.assert_allclose(ta, za)
        np.testing.assert_allclose(tb, zb)
        vv[:, 1] += 45
        self.assertFalse(fusion.feature_depths(a, b, uv, vv)[0].any())

    def test_multiple_yaws_at_one_other_station_are_one_depth_vote(self):
        a = world.patrol.camera((0, 0, 0)).resized(72, 48)
        b = world.patrol.camera((0, 1, 0)).resized(72, 48)
        rgb = np.full((48, 72, 3), 100, "u1")
        depth = np.full((48, 72), 4.0, "f4")
        layer = world.new_layer(a, rgb, depth, np.ones_like(depth, bool), 0)
        views = [{"camera": x} for x in ("C01", "C02", "C02")]
        support, conflict, _, pan = fusion.evidence(
            0, layer, [a, b, b], views, [rgb] * 3, [depth] * 3
        )
        self.assertEqual(support.max(), 1)
        self.assertGreater(support.sum(), 0)
        self.assertFalse(conflict.any())
        self.assertFalse(pan.any())

    def test_pose_ids_and_explicit_target_survive_route_order(self):
        p = {
            "map": {"buildings": [{"id": "library"}]},
            "cameras": [
                {
                    "number": 12,
                    "xz_m": [0.5, 1],
                    "poses": [{"yaw_deg": 360, "target": "library"}, {"yaw_deg": 35}],
                },
                {"number": 2, "xz_m": [-1, 2], "poses": [{"yaw_deg": 75}]},
            ],
        }
        rows = design.schedule(p)
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(set(by_id), {"C12-01", "C12-02", "C02-01"})
        self.assertEqual(by_id["C12-01"]["pose"], [0.5, 1.0, 0.0])
        self.assertEqual(by_id["C12-01"]["target"], "library")
        self.assertEqual(by_id["C02-01"]["pose"], [-1.0, 2.0, 75.0])

    @unittest.skipUnless(
        find_spec("scipy"), "SciPy required for dense ray-field interpolation"
    )
    def test_scale_and_boundary_preserve_image_ray_and_recover_depth(self):
        cam = world.patrol.camera((0, 0, 20)).resized(72, 48)
        raw = np.full((48, 72), 4.0, np.float32)
        old = raw * 1.5
        old[:, 29:36] += 0.6
        known = np.indices(raw.shape)[1] < 36
        obs = Projection(np.zeros((48, 72, 3), "u1"), old, np.ones_like(raw), known)
        corrected, scaled, info = world.align(raw, cam, obs, known)
        self.assertAlmostEqual(info["scale"], 1.5, places=5)
        self.assertTrue(np.all(corrected[known] == scaled[known]))
        self.assertGreater(corrected[24, 36], scaled[24, 36])
        self.assertAlmostEqual(float(corrected[-1, -1]), 6.0, places=5)
        xyz = world.optical_center(cam) + cam.rays()[24, 36] * corrected[24, 36]
        self.assertTrue(np.allclose(cam.project(xyz[None])[0], [36, 24]))

    def test_new_surface_cannot_reoccupy_known_pixel_or_precede_old_wall(self):
        cam = world.patrol.camera((0, 0, 0)).resized(54, 36)
        depth = np.full((36, 54), 4.0, np.float32)
        rgb = np.full((36, 54, 3), 100, "u1")
        blank = np.zeros_like(depth, bool)
        self.assertEqual(len(world.new_layer(cam, rgb, depth, blank, 1)), 0)
        layer = world.new_layer(cam, rgb, depth, ~blank, 1)
        self.assertGreater(len(layer), 0)
        self.assertEqual(len(world.protect(layer, [(cam, depth + 1)])), 0)
        self.assertEqual(len(world.protect(layer, [(cam, depth - 1)])), len(layer))
