import unittest

import cv2
import numpy as np

from reconstruction.harbor_camera_coverage import sight
from reconstruction.lucid_reference_fusion import feature_depths
from reconstruction.town_geometry import camera_at
from reconstruction.warehouse_budget import spread
from reconstruction.warehouse_stereo import matches


class WarehouseControls(unittest.TestCase):
    def test_textured_plane_with_known_disparity(self):
        rng = np.random.default_rng(378)
        h, w = 100, 160
        mono = cv2.GaussianBlur(rng.integers(0, 256, (h, w), dtype="u1"), (3, 3), 0)
        im = cv2.cvtColor(mono, cv2.COLOR_GRAY2RGB)
        edit = np.zeros((h, w), bool)
        edit[10:-10, 10:-10] = True
        right = np.zeros_like(im)
        right[:, :-10] = im[:, 10:]
        pts, _ = matches([{"rgb": im, "edit": edit}, {"rgb": right, "edit": edit}])
        cams = [camera_at(0, z, 0, size=(w, h)) for z in (0, 0.7)]
        good, depth, _ = feature_depths(*cams, pts[:, 0], pts[:, 1])
        self.assertGreater(int(good.sum()), 25)
        self.assertAlmostEqual(
            np.median(depth[good]), cams[0].focal * 0.7 / 10, places=2
        )

    def test_opaque_wall_blocks_only_intersecting_rays(self):
        layout = {"buildings": [{"footprint_m": [1, -1, 2, 1]}]}
        _, visible = sight(
            np.array([0, 0]), np.array([[3, 0], [0, 3], [0, 13]]), layout, 12
        )
        self.assertEqual(visible.tolist(), [False, True, False])

    def test_density_changes_allocation_at_equal_count(self):
        x, y = np.meshgrid(np.arange(12), np.arange(12))
        xy = np.column_stack((x.ravel(), y.ravel()))
        edge = (xy[:, 0] < 4).astype(float)
        a, b = [spread(xy, edge, 24, d) for d in (False, True)]
        self.assertEqual(len(set(b)), len(set(a)))
        self.assertGreater(edge[b].sum(), edge[a].sum())
