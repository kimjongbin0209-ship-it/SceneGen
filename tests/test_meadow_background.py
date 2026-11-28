import unittest

import numpy as np

from reconstruction.meadow_background import animal_mask
from reconstruction.meadow_dust import STAGES
from reconstruction.meadow_seam_by_station import category


def ground(h=200, w=320):
    """A flat field seen from eye level: depth falls off as 1 / (rows below the horizon)."""
    rows = 2000.0 / (np.arange(h, dtype="f4") + 10.0)
    return np.repeat(rows[:, None], w, axis=1)


def meadow():
    """Ground receding towards the horizon, two near animals and a far tree."""
    depth = ground()
    depth[120:160, 40:100] = 8.0      # cow A
    depth[110:150, 170:240] = 9.0     # cow B
    depth[40:90, 270:290] = 25.0      # tree: stands out, but too far to be an animal
    return depth


class AnimalMaskTest(unittest.TestCase):
    def test_masks_the_two_near_animals_and_their_halo(self):
        depth = meadow()
        mask = animal_mask(depth, halo=3)
        self.assertTrue(mask[120:160, 40:100].all())
        self.assertTrue(mask[110:150, 170:240].all())
        # The halo reaches past the silhouette, where a monocular depth blends the layers.
        self.assertTrue(mask[118, 70] and mask[140, 102])
        self.assertFalse(mask[40:90, 270:290].any())
        self.assertFalse(mask[:60].any())
        self.assertLess(mask.mean(), 0.15)

    def test_large_animal_is_filled_not_a_ring(self):
        depth = ground()
        depth[100:190, 60:260] = 9.0   # wider and taller than the 41 px foreground window
        mask = animal_mask(depth, halo=2)
        self.assertTrue(mask[100:190, 60:260].all())

    def test_no_animals_no_mask(self):
        self.assertFalse(animal_mask(ground()).any())


class SeenFromFrontTest(unittest.TestCase):
    def test_front_itself_is_identity_and_rotation_shifts(self):
        from reconstruction.meadow_background import seen_from_front
        from reconstruction.town_geometry import camera_at

        front = camera_at(0.0, 0.0, 0.0, size=(160, 90))
        mask = np.zeros((90, 160), bool)
        mask[:, 120:] = True  # the right edge of the Front view
        np.testing.assert_array_equal(seen_from_front(front, front, mask), mask)
        turned = seen_from_front(camera_at(0.0, 0.0, 20.0, size=(160, 90)), front, mask)
        self.assertTrue(turned.any())
        # Turned one way the right edge moves towards the centre, the other way it leaves the view.
        other = seen_from_front(camera_at(0.0, 0.0, -20.0, size=(160, 90)), front, mask)
        self.assertNotEqual(turned[45].argmax() if turned[45].any() else -1,
                            other[45].argmax() if other[45].any() else -1)


class SourceRangesTest(unittest.TestCase):
    def test_shared_layers_are_their_own_stage(self):
        stage = {name: select for name, select, _ in STAGES}
        ids = np.array([0, 3, 20, 37, 40, 44, 80, 200])
        self.assertEqual([n for n in stage if stage[n](ids[4:6]).all()], ["shared"])
        self.assertTrue(stage["stations"](ids[2:4]).all())
        self.assertEqual([category(s, 4) for s in (21, 30, 40, 44, 90, 210)],
                         ["station-pan", "station-moved", "shared", "shared", "gaps", "background"])


if __name__ == "__main__":
    unittest.main()
