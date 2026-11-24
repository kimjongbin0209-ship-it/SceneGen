import unittest

import cv2
import numpy as np

from reconstruction.harbor_endpoint_capture import (
    architectural_reference,
    auxiliary,
    latent_callback,
)
from reconstruction.harbor_endpoint_stereo import measure


class EndpointStereoTests(unittest.TestCase):
    def test_one_way_diffusion_keeps_anchor_latents_and_unmasked_pixels(self):
        import torch

        latent = torch.stack((torch.ones(1, 3, 3), torch.zeros(1, 3, 3)))
        grid = torch.zeros(2, 3, 3, 2)
        mask = torch.zeros(2, 1, 3, 3, dtype=torch.bool)
        mask[1, 0, 1, 1] = True
        trace = []
        callback = latent_callback(grid, mask, True, trace)
        actual = callback(None, 0, 0, {"latents": latent})["latents"]
        self.assertTrue(torch.equal(actual[0], latent[0]))
        self.assertTrue(torch.equal(actual[~mask], latent[~mask]))
        self.assertAlmostEqual(actual[1, 0, 1, 1].item(), 0.35, places=6)
        self.assertEqual(len(trace), 1)

    def test_outline_strengthens_transition_without_moving_it(self):
        ramp = np.tile(np.repeat([85, 165], 64).astype("u1"), (72, 1))
        ramp = cv2.GaussianBlur(ramp, (0, 0), 3)
        im = cv2.cvtColor(ramp, cv2.COLOR_GRAY2RGB)
        treated = architectural_reference(im)[36, :, 0].astype(float)
        self.assertLessEqual(abs(np.argmax(np.diff(treated)) - 63), 4)
        self.assertGreater(
            np.diff(treated).max(), np.diff(ramp[36].astype(float)).max()
        )

    def test_triangulates_edited_texture_at_known_depth(self):
        size = (384, 216)
        cams = [
            auxiliary(
                {"pose": [0, z, 0], "pitch_deg": 0, "hfov_deg": 90, "height_m": 1.5},
                size,
            )
            for z in (0.0, 1.0)
        ]
        rng = np.random.default_rng(135)
        texture = cv2.GaussianBlur(rng.integers(0, 256, size[::-1], "u1"), (3, 3), 0)
        right = cv2.warpAffine(texture, np.float32([[1, 0, -24], [0, 1, 0]]), size)
        mask = np.zeros_like(texture, bool)
        mask[50:163, 136:244] = True
        plan = {"proxy_xz": [8.0, 0.0], "height_range_m": [-1.0, 4.0]}
        colors = [cv2.cvtColor(x, cv2.COLOR_GRAY2RGB) for x in (texture, right)]
        xyz, xy, _, stats = measure(cams, colors, [mask, mask], plan)
        self.assertGreater(len(xyz), 20)
        np.testing.assert_allclose(np.median(xyz[:, 0]), 8.0, atol=0.05)
        self.assertLess(stats["wrong_row_reciprocal"], 0.05 * stats["reciprocal"])
        for camera, measured in zip(cams, xy.transpose(1, 0, 2), strict=True):
            self.assertLess(
                np.linalg.norm(camera.project(xyz)[0] - measured, axis=1).max(), 1.2
            )
        empty, _, _, _ = measure(cams, colors, [mask, mask & False], plan)
        self.assertEqual(len(empty), 0)
