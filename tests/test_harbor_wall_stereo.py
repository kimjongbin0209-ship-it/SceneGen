import unittest

import numpy as np

from reconstruction.harbor_wall_stereo import latent_correspondences, reciprocal_cloud
from reconstruction.keyframe_mask import optical_center
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import Projection


class WallStereoTest(unittest.TestCase):
    def setUp(self):
        size = (64, 40)
        self.a = camera_at(0, 0, 0, size)
        self.b = camera_at(0, 0.5, 0, size)
        h, w = size[::-1]
        z = self.a.focal * 0.5 / 4
        self.depth = np.full((h, w), z, np.float32)
        self.rgb = np.full((h, w, 3), 128, np.uint8)
        self.roi = np.ones((h, w), bool)
        self.obs = Projection(self.rgb, self.depth, np.zeros((h, w), np.float32), ~self.roi)
        self.views = [(c, self.obs, self.roi, self.rgb) for c in (self.a, self.b)]

    def match(self, depths, colors):
        return reciprocal_cloud(self.views, colors, depths, self.a, self.roi, [])

    def test_exact_plane_requires_reciprocal_depth_and_color(self):
        cloud, result = self.match([self.depth, self.depth], [self.rgb, self.rgb])
        self.assertGreater(len(cloud), 500)
        self.assertLess(result["max_roundtrip_px"], 1e-4)
        self.assertLess(result["max_relative_depth_difference"], 1e-5)
        for depth, color in ((self.depth * 1.25, self.rgb), (self.depth, self.rgb - 100)):
            self.assertIsNone(self.match([self.depth, depth], [self.rgb, color])[0])

    def test_warp_excludes_unedited_latents_in_either_view(self):
        pts = optical_center(self.a) + self.a.rays() * self.depth[..., None]
        one = self.roi.copy()
        one[:, :24] = False
        grid, valid = latent_correspondences([self.a, self.a], [self.roi, one], pts.reshape(-1, 3))
        self.assertTrue(valid[:, :, 4:7].all())
        self.assertFalse(valid[:, :, :3].any())
        self.assertTrue(np.isfinite(grid).all())


if __name__ == "__main__":
    unittest.main()
