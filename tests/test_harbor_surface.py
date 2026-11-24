import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from reconstruction.harbor_surface_fusion import feature_fusion, surface_scales
from reconstruction.harbor_surface_tracks import pair_tracks, ray_interval, warp
from reconstruction.town_geometry import camera_at


class LocalSurfaceTests(unittest.TestCase):
    def test_reciprocal_tracks_on_metric_plane_and_wrong_scanline_control(self):
        rng = np.random.default_rng(1123)
        cams = [camera_at(0, z, 0, size=(384, 216)) for z in (0, 1)]
        left = cv2.GaussianBlur(rng.integers(0, 256, (216, 384), dtype="u1"), (3, 3), 0)
        right = cv2.warpAffine(
            left, np.float32([[1, 0, -cams[0].focal / 8], [0, 1, 0]]), (384, 216)
        )
        bank = SimpleNamespace(
            cameras=cams,
            color=[cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) for im in (left, right)],
        )
        tracks, _ = pair_tracks(
            bank, 0, 1, np.array([6.0, 0.0, -1.0]), np.array([10.0, 3.0, 2.0])
        )
        data = np.array(tracks)
        good = data[:, 10] == 0
        self.assertGreater(good.sum(), 50)
        self.assertLess(np.median(abs(data[good, 2] - 8)), 0.12)
        self.assertLess((~good).sum(), good.sum() * 0.05)

    def test_behind_camera_and_parallel_slab(self):
        c = camera_at(0, 0, 0, size=(384, 216))
        opposite = camera_at(0, 0, 180, size=(384, 216))
        im = np.ones((216, 384, 3), "u1") * 100
        _, _, visible, _ = warp(
            opposite, im, c.intrinsic, c.world_to_camera[:, :3], c.rays()
        )
        self.assertFalse(visible.any())
        r = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
        _, _, ok = ray_interval(
            np.zeros(3), r, np.array([1.0, -1.0, 0.5]), np.array([3.0, 1.0, 3.0])
        )
        self.assertEqual(ok.tolist(), [False, True])

    def test_crossfit_never_uses_queried_depth_or_overlapping_patches(self):
        x, y = np.meshgrid(np.arange(4) * 13.0, np.arange(4) * 13.0)
        xy = np.c_[x.ravel(), y.ravel()]
        uv = np.stack((xy, xy - [8.0, 0.0]), axis=1)
        xyz = np.c_[xy * 0.015, np.full(len(xy), 4.0)]
        logs = np.tile(np.log([0.65, 1.5]), (len(xy), 1))
        logs[5] = [9.0, 9.0]
        scale, support = surface_scales(xyz, uv, logs)
        self.assertGreaterEqual(support[5], 3)
        np.testing.assert_allclose(scale[5], [0.65, 1.5])
        _, empty = surface_scales(xyz, uv * 0.05, logs)
        self.assertEqual(empty.max(), 0)

    def test_independent_feature_and_depth_gates(self):
        cams = [camera_at(0, z, 0, size=(384, 216)) for z in (0, 1)]
        xyz = np.array([[6.0, 1.0, 0.5], [7.0, 1.0, 1.0]])
        uv, z = zip(*(cam.project(xyz) for cam in cams), strict=True)
        target = np.stack(z, 1)
        data = {"xyz": xyz, "views": np.array([[0, 1], [0, 1]]), "uv": np.stack(uv, 1)}
        depth = target.copy()
        depth[1] *= 2
        out, accept = feature_fusion(
            SimpleNamespace(cameras=cams), data, depth, np.ones(2, bool)
        )
        self.assertEqual(accept.tolist(), [True, False])
        np.testing.assert_allclose(out[0], xyz[0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
