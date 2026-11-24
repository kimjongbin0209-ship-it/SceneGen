import unittest

import numpy as np

from reconstruction.hypersim_visibility import camera, SIZE, visibility


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        w, h = SIZE
        self.k = np.array([[240.0, 0, (w - 1) / 2], [0, 240.0, (h - 1) / 2], [0, 0, 1.0]])
        self.pose = np.eye(4)
        self.source = camera(self.k, self.pose)
        self.depth = np.full((h, w), 4.0, np.float32)

    def test_same_center_rotation_reveals_only_frustum(self):
        a = np.deg2rad(10)
        pose = self.pose.copy()
        pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        valid, edit, hidden = visibility(self.source, self.depth, camera(self.k, pose), self.depth)
        self.assertTrue(valid.all())
        self.assertTrue(edit.any())
        self.assertFalse(edit.all() or hidden.any())

    def test_inside_frustum_depth_order_and_unknown(self):
        pose = self.pose.copy()
        pose[0, 3] = 0.25
        target = camera(self.k, pose)
        observed = self.depth.copy()
        observed[:, :120] = 2.0
        observed[:, 150:210] = np.nan
        valid, edit, hidden = visibility(self.source, observed, target, self.depth)
        self.assertTrue(valid[100, 35] and edit[100, 35] and hidden[100, 35])
        self.assertFalse(valid[100, 165] or edit[100, 165])
        self.assertTrue(valid[100, 255] and not edit[100, 255])
        self.assertTrue(valid[100, -1] and edit[100, -1] and not hidden[100, -1])


if __name__ == "__main__":
    unittest.main()
