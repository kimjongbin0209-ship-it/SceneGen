import unittest
from types import SimpleNamespace

import numpy as np

from reconstruction.geometry import Camera
from reconstruction.inpaint_visibility import LABELS, visibility
from reconstruction.re10k import CapturedPose


W, H = 64, 48
K = np.array([[40., 0, (W - 1) / 2], [0, 40., (H - 1) / 2], [0, 0, 1]])


def view(center_x, depth):
    """A camera looking down +z from (center_x, 0, 0) with a given depth image."""
    world_to_camera = np.hstack((np.eye(3), [[-center_x], [0], [0]]))
    camera = Camera(CapturedPose(np.array([center_x, 0., 0.])), K, W, H, world_to_camera)
    return SimpleNamespace(camera=camera, read_depth=lambda: depth.astype(np.float32))


class VisibilityTest(unittest.TestCase):
    def test_wall_seen_shifted_out_of_frustum_and_occluded(self):
        wall = np.full((H, W), 2.0)
        edit = np.ones((H, W), bool)
        edit[:, :4] = False
        # Same pose: every edit pixel was seen.
        labels = visibility(view(0, wall), view(0, wall), edit)
        self.assertTrue((labels[edit] == LABELS["seen"]).all())
        self.assertTrue((labels[~edit] == LABELS["preserved"]).all())
        # Target moved +0.5 m: its right columns fall outside the reference frustum.
        labels = visibility(view(0, wall), view(0.5, wall), edit)
        self.assertEqual(labels[24, 62], LABELS["outside"])
        self.assertEqual(labels[24, 20], LABELS["seen"])
        # A near occluder in the reference hides part of the wall the target sees.
        near = wall.copy()
        near[:, 28:40] = 0.8
        labels = visibility(view(0, near), view(0, wall), edit)
        self.assertEqual(labels[24, 34], LABELS["occluded"])
        self.assertEqual(labels[24, 10], LABELS["seen"])

    def test_missing_target_depth(self):
        wall = np.full((H, W), 2.0)
        hole = wall.copy()
        hole[10, 10] = 0
        labels = visibility(view(0, wall), view(0, hole), np.ones((H, W), bool))
        self.assertEqual(labels[10, 10], LABELS["nodepth"])


if __name__ == "__main__":
    unittest.main()
