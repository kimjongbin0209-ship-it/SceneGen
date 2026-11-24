import unittest

import numpy as np

from reconstruction.meadow_panorama import anchor_to_cylinder, plate
from reconstruction.town_geometry import camera_at


class PanoramaTest(unittest.TestCase):
    def test_anchor_round_trip_and_rotated_station(self):
        anchor = camera_at(0.0, 0.0, 0.0, size=(320, 180))
        rng = np.random.default_rng(0)
        image = np.repeat(np.repeat(rng.integers(0, 255, (18, 32, 3), dtype=np.uint8), 10, 0), 10, 1)
        pano, known = anchor_to_cylinder(image, anchor)
        self.assertEqual(pano.shape[0], 180)
        self.assertTrue(known[90, pano.shape[1] // 2])
        back, valid = plate(pano, anchor, anchor)
        inner = valid.copy()
        inner[:20], inner[-20:], inner[:, :20], inner[:, -20:] = False, False, False, False
        diff = np.abs(back.astype(int) - image.astype(int))[inner].mean()
        self.assertLess(diff, 12)
        # A station turned 20 degrees sees the same panorama content shifted, not new content.
        turned = camera_at(0.0, 0.0, 20.0, size=(320, 180))
        _, valid = plate(pano, anchor, turned)
        self.assertTrue(valid.all())
        far = camera_at(0.0, 0.0, 70.0, size=(320, 180))
        _, valid = plate(pano, anchor, far)
        self.assertFalse(valid.all())


if __name__ == "__main__":
    unittest.main()
