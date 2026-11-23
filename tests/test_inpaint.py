import unittest

import numpy as np

from reconstruction.inpaint import ARMS, InpaintConfig, blend, fill, grow, poisson


def textured(h=48, w=64, seed=378):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w]
    base = np.stack((2 * x + 40, 3 * y + 20, x + y + 60), axis=-1)
    return np.clip(base + rng.integers(-6, 7, (h, w, 3)), 0, 255).astype(np.uint8)


def box(h=48, w=64, top=12, left=16, size=20):
    edit = np.zeros((h, w), bool)
    edit[top:top + size, left:left + size] = True
    return edit


class InpaintConfigTest(unittest.TestCase):
    def test_default_is_the_original_call(self):
        self.assertEqual(ARMS["base"], InpaintConfig(steps=32, strength=0.70, cfg=5.0))
        self.assertEqual((ARMS["base"].dilate_px, ARMS["base"].fill, ARMS["base"].blend), (0, "guide", "none"))

    def test_dilation_requires_restoring_locked_pixels(self):
        with self.assertRaises(ValueError):
            InpaintConfig(dilate_px=4)


class MaskOpsTest(unittest.TestCase):
    def test_grow_is_a_superset_by_the_radius(self):
        edit = box()
        grown = grow(edit, 3)
        self.assertTrue(grown[edit].all())
        self.assertTrue(grown[12, 13] and not grown[12, 12])
        np.testing.assert_array_equal(grow(edit, 0), edit)

    def test_fill_only_touches_the_region(self):
        guide, edit = textured(), box()
        filled = fill(guide, edit, "telea")
        np.testing.assert_array_equal(filled[~edit], guide[~edit])
        np.testing.assert_array_equal(fill(guide, edit, "guide"), guide)
        for mode in ("pyramid", "nearest", "hybrid"):
            np.testing.assert_array_equal(fill(guide, edit, mode)[~edit], guide[~edit])

    def test_pyramid_fill_extrapolates_smoothly(self):
        guide, edit = textured(), box()
        flat = np.full_like(guide, 90)
        flat[edit] = 255
        filled = fill(flat, edit, "pyramid")
        self.assertTrue((np.abs(filled[edit].astype(int) - 90) <= 1).all())
        ramp = fill(guide, edit, "pyramid").astype(int)
        # Inside a horizontal colour ramp the fill stays between the left and right borders.
        row = ramp[22, 16:36, 0]
        self.assertTrue(guide[22, 15, 0] - 8 <= row.min() and row.max() <= guide[22, 36, 0] + 8)


class TownGuideTest(unittest.TestCase):
    def test_nearest_fill_matches_the_world_guide(self):
        from types import SimpleNamespace

        from reconstruction.town_memory import guide_image

        guide, edit = textured(), box()
        projection = SimpleNamespace(supported=np.ones(edit.shape, bool), rgb=guide)
        np.testing.assert_array_equal(fill(guide, edit, "nearest"), guide_image(projection, edit))


class BlendTest(unittest.TestCase):
    def test_outside_the_edit_is_locked_bit_for_bit(self):
        keep, edit = textured(), box()
        raw = textured(seed=1)
        for mode in ("hard", "poisson"):
            out = blend(raw, keep, edit, mode)
            np.testing.assert_array_equal(out[~edit], keep[~edit])

    def test_hard_mode_is_the_original_paste(self):
        keep, edit = textured(), box()
        raw = textured(seed=1)
        np.testing.assert_array_equal(blend(raw, keep, edit, "hard"), np.where(edit[..., None], raw, keep))

    def test_poisson_removes_a_constant_colour_shift(self):
        keep, edit = textured(), box()
        raw = keep.astype(np.int16)
        raw[edit] += 25  # same texture, shifted colour: a typical VAE or latent seam
        raw = np.clip(raw, 0, 255).astype(np.uint8)
        hard = np.abs(blend(raw, keep, edit, "hard").astype(int) - keep.astype(int))[edit].mean()
        out = np.abs(poisson(raw, keep, edit).astype(int) - keep.astype(int))[edit].mean()
        self.assertGreater(hard, 20)
        self.assertLess(out, 3)

    def test_poisson_keeps_interior_texture(self):
        keep, edit = textured(), box()
        raw = np.full_like(keep, 128)
        raw[22:26, 26:30] = 255  # a bright detail well inside the edit
        out = poisson(raw, keep, edit).astype(int)
        self.assertGreater(out[23, 27].mean() - out[14, 18].mean(), 60)

    def test_poisson_mask_touching_the_image_border(self):
        keep = textured()
        edit = np.zeros(keep.shape[:2], bool)
        edit[:, :10] = True
        out = poisson(keep, keep, edit)
        np.testing.assert_array_equal(out[~edit], keep[~edit])
        self.assertLess(np.abs(out.astype(int) - keep.astype(int))[edit].mean(), 6)


if __name__ == "__main__":
    unittest.main()
