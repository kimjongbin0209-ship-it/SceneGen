import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reconstruction import hypersim_fusion as bench
from reconstruction.hypersim_anchor_alignment import basis, matches
from reconstruction.hypersim_side_alignment import depth_witness
from reconstruction.hypersim_visibility import camera
from reconstruction.town_memory import Projection


class SideAlignmentTests(unittest.TestCase):
    def test_only_unedited_observations_anchor_the_scale(self):
        shape = (16, 16)
        raw = np.full(shape, 2, np.float32)
        edit = np.zeros(shape, bool)
        edit[:, 8:] = True
        observed = np.where(edit, 40, 4).astype(np.float32)
        obs = Projection(None, observed, None, np.ones(shape, bool))
        anchors = basis(raw, (obs, edit, None), np.full(shape, np.nan))
        np.testing.assert_allclose(anchors[..., 1], np.log(2), rtol=1e-6)
        np.testing.assert_array_equal(anchors[..., 2:], 0)

    def test_featureless_generated_views_supply_no_stereo_depth(self):
        shape = (32, 32)
        rgb = np.full((*shape, 3), 93, np.uint8)
        a, d = matches({"ca": rgb, "cd": rgb.copy(), "za": np.full(shape, 2.0)})
        self.assertFalse(np.isfinite(a).any())
        self.assertFalse(np.isfinite(d).any())

    def test_virtual_side_depth_requires_two_consistent_front_surfaces(self):
        k = np.array([[20, 0, 7.5], [0, 20, 7.5], [0, 0, 1.0]])
        pose = np.eye(4)
        side = replace(camera(k, pose), width=16, height=16)
        first = np.full((16, 16), 2.0, np.float32)
        second = np.full_like(first, 2.04)
        second[:8] = 3.0
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "FRAMES", Path(tmp)):
            root = Path(tmp) / "scene"
            root.mkdir()
            np.savez(root / "0000.npz", depth=first, K=k, c2w=pose)
            self.assertFalse(np.isfinite(depth_witness("scene", side)).any())
            np.savez(root / "0001.npz", depth=second, K=k, c2w=pose)
            z = depth_witness("scene", side)
        self.assertFalse(np.isfinite(z[:8]).any())
        np.testing.assert_allclose(z[8:], 2.02, rtol=1e-6)
