import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from reconstruction.hypersim_keyframes import union_visibility
from reconstruction.keyframe_mask import Keyframe, keyframe_edit
from reconstruction.keyframe_depth import calibrated_history
from reconstruction.surface_projection import raster_surface
from reconstruction.gaussian_cpu import render as cpu_render
from reconstruction.harbor_disocclusion import place_behind_occluder, protected_footprints, route_pose, sky_layer
from reconstruction.geometry import initialize
from reconstruction.town_geometry import camera_at
from reconstruction.town_memory import Projection, complete_view, holes


class KeyframeMaskTest(unittest.TestCase):
    def setUp(self):
        self.size = (64, 40)
        self.depth = np.full(self.size[::-1], 3., np.float32)
        self.rgb = np.full((*self.size[::-1], 3), 40, np.uint8)
        self.ref = camera_at(0, 0, 0, self.size)
        self.last = Keyframe("last", self.ref, self.depth, self.rgb)

    def render(self, support=True):
        ok = np.full(self.depth.shape, support, bool)
        return Projection(np.zeros_like(self.rgb), self.depth, ok.astype(np.float32), ok)

    def test_rotation_preserves_rgb_without_depth_and_revisits(self):
        target = camera_at(0, 0, 16, self.size)
        no_z = np.full_like(self.depth, np.nan)
        source = Keyframe("last", self.ref, no_z, self.rgb)
        render = self.render(False)
        edit, rgb, rec, info = keyframe_edit(target, render, holes(render), [source])
        _, truth, _ = union_visibility([(self.ref, self.depth)], target, self.depth)
        np.testing.assert_array_equal(edit, truth)
        self.assertEqual(info["mode"], "rotation")
        self.assertTrue(rec.any() and edit.any())
        np.testing.assert_array_equal(rgb[rec], self.rgb[rec])
        revisit = Keyframe("older", target, no_z, self.rgb)
        self.assertFalse(keyframe_edit(target, render, holes(render), [revisit, source])[0].any())

    def test_older_surface_recovers_an_observation_missing_in_latest_view(self):
        target = camera_at(0, .6, 0, self.size)
        older = Keyframe("older", camera_at(0, 1.2, 0, self.size), self.depth, self.rgb + 30)
        render = self.render(False)
        one = keyframe_edit(target, render, holes(render), [self.last])
        many = keyframe_edit(target, render, holes(render), [older, self.last])
        self.assertTrue(one[0][20, 61])
        self.assertFalse(many[0][20, 61])
        self.assertTrue(many[2][20, 61])
        np.testing.assert_array_equal(many[1][20, 61], older.rgb[20, 61])

    def test_depth_step_reveals_previously_occluded_wall_despite_splat_support(self):
        target = camera_at(0, .6, 0, self.size)
        wall = np.full_like(self.depth, 4.)
        foreground = wall.copy()
        foreground[:, :32] = 2.
        render = Projection(self.rgb, wall, np.ones_like(wall), np.ones_like(wall, bool))
        key = Keyframe("old", self.ref, foreground, self.rgb)
        baseline = holes(render)
        edit = keyframe_edit(target, render, baseline, [key])[0]
        _, truth, hidden = union_visibility([(self.ref, foreground)], target, wall)
        self.assertTrue(hidden[20, 22] and truth[20, 22] and edit[20, 22])
        self.assertFalse(baseline[20, 22] or edit[20, 45])

    def test_missing_source_depth_is_inconclusive_inside_frustum(self):
        target = camera_at(0, .1, 0, self.size)
        missing = Keyframe("missing", self.ref, np.full_like(self.depth, np.nan), self.rgb)
        for support in (True, False):
            render = self.render(support)
            base = holes(render)
            edit = keyframe_edit(target, render, base, [missing])[0]
            self.assertEqual(edit[20, 32], base[20, 32])

    def test_visibility_union_ignores_ambiguous_surface_unless_other_view_saw_it(self):
        target = camera_at(0, .1, 0, self.size)
        missing = np.full_like(self.depth, np.nan)
        valid, new, _ = union_visibility([(self.ref, missing)], target, self.depth)
        self.assertFalse(valid[20, 32])
        valid, new, _ = union_visibility([(self.ref, missing), (target, self.depth)], target, self.depth)
        self.assertTrue(valid[20, 32])
        self.assertFalse(new[20, 32])

    def test_scale_calibration_requires_spatial_track_support(self):
        other = Keyframe("other", camera_at(0, .6, 0, self.size), self.depth, self.rgb)
        xy = [(x, y) for y in (5, 15, 25, 35) for x in (5, 15, 25, 35, 45, 55)]
        samples = np.array([[x, y, np.log(1.2)] for x, y in xy])
        with patch("reconstruction.keyframe_depth.depth_tracks", return_value=[samples, samples]):
            calibrated, n = calibrated_history([self.last, other])
        self.assertEqual(n, [24, 24])
        np.testing.assert_allclose(calibrated[0].depth, 1.2 * self.depth, rtol=1e-6)
        self.assertTrue((self.last.depth == 3.).all())
        clustered = samples.copy()
        clustered[:, :2] = (3, 4)
        with patch("reconstruction.keyframe_depth.depth_tracks", return_value=[clustered, clustered]):
            original, n = calibrated_history([self.last, other])
        self.assertEqual(n, [0, 0])
        self.assertIs(original[0], self.last)

    def test_stretched_surface_does_not_bridge_the_occlusion_gap(self):
        depth = self.depth.copy()
        # All local steps pass the 5.5% continuity check, yet this surface
        # stretches strongly in the translated camera.
        depth[:, 28:38] = 3. * 1.045 ** np.arange(10)
        depth[:, 38:] = depth[0, 37]
        target = camera_at(0, 1.5, 0, self.size)
        raw = raster_surface(depth, None, self.ref, target)[1]
        filtered = raster_surface(depth, None, self.ref, target, max_stretch=1.3)[1]
        self.assertTrue((np.isfinite(raw) & ~np.isfinite(filtered)).any())
        self.assertTrue(np.isfinite(filtered).any())

    def test_sky_depends_on_direction_and_keeps_unknown_directions_transparent(self):
        sky = self.depth > 0
        sky[:, :16] = False
        moved = camera_at(0, .5, 0, self.size)
        observations = [(self.ref, self.rgb, sky)]
        anchor, _ = sky_layer(self.ref, observations)
        translated, _ = sky_layer(moved, observations)
        np.testing.assert_array_equal(anchor, translated)
        np.testing.assert_array_equal(anchor[..., 3] > 0, sky)
        np.testing.assert_array_equal(anchor[..., :3][sky], self.rgb[sky])
        self.assertTrue(np.allclose(route_pose((2.6,.52,75), (4,.72,76), 1.19), (3.433,.639,75.64078525)))

    def test_thin_edit_accepts_footprint_only_behind_its_existing_neighbors(self):
        edit = np.zeros_like(self.depth, bool)
        edit[20, 32] = True
        depths = np.where(edit, 4., np.nan)
        layer = initialize(self.ref, self.rgb, depths, 1, 2)
        self.assertTrue(protected_footprints(layer, self.ref, edit, self.render())[0])
        distant = Projection(self.rgb, self.depth + 2., np.ones_like(self.depth), ~edit)
        self.assertFalse(protected_footprints(layer, self.ref, edit, distant)[0])
        self.assertFalse(protected_footprints(layer, self.ref, edit, self.render(False))[0])

    def test_cpu_coverage_distinguishes_empty_rays_and_front_depth(self):
        z = self.depth.copy()
        z[:, 32:] = np.nan
        cloud = initialize(self.ref, self.rgb, z, 1, 1)
        projection = cpu_render(cloud, self.ref)
        self.assertTrue(projection.supported[20, 12])
        self.assertFalse(projection.supported[20, 60])
        self.assertAlmostEqual(float(projection.depth[20, 12]), 3., places=4)

    def test_generated_background_stays_behind_a_protected_prior_surface(self):
        target = camera_at(0, .05, 0, self.size)
        cloud = initialize(target, self.rgb, self.depth, 2, 2)
        observed = self.render()
        prior = [("source", self.ref, Projection(observed.rgb, self.depth-.02, observed.alpha, observed.supported)),
                 ("target", target, self.render(False))]
        accepted, blocked, pushed = place_behind_occluder(cloud, target, np.ones_like(self.depth, bool), prior)
        self.assertGreater(blocked, 0)
        self.assertGreater(sum(pushed.values()), 0)
        self.assertLessEqual(len(accepted), len(cloud))
        _, z = target.project(accepted.means)
        self.assertTrue(np.all(z <= self.depth.max()*1.1 + 1e-5))

    def test_complete_view_sends_the_saved_mask_to_generator_for_both_motions(self):
        class GenerationReached(Exception):
            pass

        render = self.render()
        prior = [("last", self.ref, Projection(self.rgb, self.depth, render.alpha, render.supported))]
        plan = {"extension_prompt": "harbor", "negative_prompt": "", "generation_size_px": self.size,
                "frozen_offload_mib": 0}
        for target in (camera_at(0, .6, 0, self.size), camera_at(0, 0, 16, self.size)):
            expected, _, _, _ = keyframe_edit(target, render, holes(render), [self.last])
            self.assertTrue(expected.any())
            with TemporaryDirectory() as tmp, patch("reconstruction.town_memory.observe", return_value=render), \
                    patch("reconstruction.town_memory.generate", side_effect=GenerationReached) as generate:
                with self.assertRaises(GenerationReached):
                    complete_view(None, target, prior, None, None, [1], plan, Path(tmp), None,
                                  SimpleNamespace(measure=lambda _: nullcontext()))
                saved = cv2.imread(str(Path(tmp) / "edit.png"), cv2.IMREAD_GRAYSCALE) > 0
                np.testing.assert_array_equal(saved, expected)
                np.testing.assert_array_equal(generate.call_args.args[2], expected)


if __name__ == "__main__":
    unittest.main()
