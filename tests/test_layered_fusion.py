import unittest

import numpy as np

from reconstruction.hypersim_layered_fusion import SCALES, ceilings, eligible
from reconstruction.hypersim_layered_views import fit_planes, make_view
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import Projection


class LayeredFusionTests(unittest.TestCase):
    def test_edit_preserves_interior_of_fully_observed_plane(self):
        cam = camera_at(0, 0, 0).resized(48, 36)
        depth = np.full((36, 48), 4.0, np.float32)
        rgb = np.zeros((36, 48, 3), np.uint8)
        obs = Projection(rgb, depth, np.ones_like(depth), np.ones(depth.shape, bool))
        view = make_view(cam, depth, cam, obs, fit_planes(cam, depth), rgb)
        self.assertFalse(view["edit"].any())
        np.testing.assert_array_equal(view["guide"], rgb)

    def test_surface_branch_requires_observed_occluder_and_background_evidence(self):
        f = np.zeros((1, 3, 21))
        f[..., 9] = [0, 1, 1]
        f[..., 8] = [0.2, 0.01, 0.2]
        accepted = eligible(f, np.ones((1, 3), bool), "surface")
        np.testing.assert_array_equal(accepted, [[False, False, True]])

    def test_oracle_does_not_credit_masked_out_or_guarded_candidates(self):
        z = np.ones((3, len(SCALES) + 8))
        z[0, 12], z[1, -1], z[2, 0] = 3, 3, 3
        allowed = np.ones(z.shape, bool)
        allowed[2, 0] = False
        d = {
            "allowed": allowed,
            "depth": z,
            "truth": np.full(3, 3.0),
            "hidden": np.ones(3, bool),
            "old_edit": np.array([True, False, True]),
        }
        r = ceilings({("scene", 0): d})["scene"]
        self.assertEqual(
            (r["old_mask_old_range"], r["old_mask_wide_range"], r["new_mask_plus_geometry"]), (0, 1, 2)
        )
