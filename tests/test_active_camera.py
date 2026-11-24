import unittest

import numpy as np

from reconstruction.hypersim_active_camera import side_pose
from reconstruction.hypersim_active_fusion import delta_render, fuse
from reconstruction.hypersim_visibility import camera
from reconstruction.keyframe_mask import optical_center
from reconstruction.town_memory import Projection


class ActiveCameraTests(unittest.TestCase):
    def test_side_camera_preserves_harbor_image_size_and_intrinsics(self):
        k = np.array([[200.0, 0, 191.5], [0, 200.0, 143.5], [0, 0, 1.0]])
        target = camera(k, np.eye(4)).resized(512, 288)
        side, _ = side_pose(target, [0.25, 0, 0], np.array([0.25, 0, 4.0]))
        self.assertEqual((side.width, side.height), (512, 288))
        np.testing.assert_allclose(side.intrinsic, target.intrinsic)

    def test_fusion_reprojects_off_axis_and_locks_observed_rays(self):
        k = np.array([[200.0, 0, 191.5], [0, 200.0, 143.5], [0, 0, 1.0]])
        a = camera(k, np.eye(4))
        d, _ = side_pose(a, [0.4, 0, -0.1], np.array([0.35, 0, 4.0]))
        np.testing.assert_allclose(optical_center(d), [0.4, 0, -0.1])
        shape = (a.height, a.width)
        ca = np.full((*shape, 3), 93, np.uint8)
        za = np.full(shape, 4.0, np.float32)
        zd = (4 - optical_center(d)[2]) / d.rays()[..., 2]
        empty = np.zeros(shape, bool)
        empty[135:145, 185:195] = True
        data = (a, za, ca, d, zd, ca, np.ones(shape, bool), empty, a)
        fused, _, _ = fuse(*data, np.ones(shape))
        np.testing.assert_allclose(fused[empty], 4.0, atol=0.005)
        self.assertTrue(np.isnan(fused[~empty]).all())
        rejected, _, _ = fuse(*data, np.full(shape, 7.0))
        self.assertTrue(np.isnan(rejected).all())
        # With no reciprocal depth match an edited RGB cannot create geometry.
        rejected, _, stages = fuse(a, za, ca, d, zd * 0.4, ca, np.ones(shape, bool), empty, a, np.ones(shape))
        self.assertFalse(stages["depth_agreement"].any())
        self.assertTrue(np.isnan(rejected).all())

    def test_new_render_support_is_scored_against_depth_and_visibility(self):
        old = Projection(
            None, np.array([[0.0, 0.0, 5.0, 0.0]]), None, np.array([[False, False, True, False]])
        )
        new = Projection(None, np.array([[5.0, 2.0, 3.0, 7.0]]), None, np.array([[True, True, True, True]]))
        truth = np.array([[5.0, 4.0, 5.0, 2.0]])
        m = delta_render(
            old, new, truth, np.array([[False, True, True, False]]), np.array([[True, False, False, False]])
        )
        self.assertEqual((m["filled"], m["filled_correct_hidden"], m["old_surface_occluded"]), (3, 1, 1))
        self.assertEqual((m["new_rendered_fg"], m["filled_visible_in_front"]), (2, 1))
