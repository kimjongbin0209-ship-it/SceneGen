import unittest
from types import SimpleNamespace

import numpy as np

from reconstruction.meadow_world import background_sources, foreground, snap_edges


class SnapEdgesTest(unittest.TestCase):
    def test_no_depth_between_layers_after_snapping(self):
        depth = np.full((40, 60), 10.0, "f4")
        depth[10:30, 20:40] = 4.0
        # A blurred silhouette, as a monocular estimator produces.
        depth[10:30, 40] = 7.0
        depth[10:30, 41] = 9.0
        snapped, edge = snap_edges(depth)
        inside = snapped[10:30, 18:44]
        self.assertTrue(np.all((np.abs(inside - 4.0) < 1e-6) | (np.abs(inside - 10.0) < 1e-6)))
        self.assertTrue(edge[20, 40] and edge[20, 41])
        # Smooth ground is left alone.
        ramp = np.tile(np.linspace(5, 6, 60, dtype="f4"), (40, 1))
        out, edge = snap_edges(ramp)
        np.testing.assert_array_equal(out, ramp)
        self.assertFalse(edge.any())

    def test_missing_depth_is_not_an_edge(self):
        depth = np.full((20, 20), 5.0, "f4")
        depth[:, :5] = np.nan
        out, edge = snap_edges(depth)
        self.assertFalse(edge.any())
        self.assertTrue(np.isnan(out[:, :5]).all())


class ForegroundTest(unittest.TestCase):
    def test_animal_next_to_hole_is_not_a_colour_source(self):
        depth = np.full((60, 80), 12.0, "f4")
        depth[20:40, 30:45] = 5.0  # the animal
        hole = np.zeros((60, 80), bool)
        hole[20:40, 45:60] = True  # disoccluded ground behind it
        depth[hole] = np.nan
        fg = foreground(depth, hole)
        self.assertTrue(fg[30, 40])
        self.assertFalse(fg[30, 10])  # ground far from the animal
        self.assertFalse(fg[hole].any())
        guide = SimpleNamespace(rgb=np.zeros((60, 80, 3), "u1"), supported=~hole)
        source, mask = background_sources(guide, depth)
        self.assertFalse(source.supported[30, 40])
        self.assertTrue(source.supported[30, 10])
        np.testing.assert_array_equal(mask, fg)


class SeatDepthTest(unittest.TestCase):
    def test_new_depth_meets_ground_not_animal(self):
        from reconstruction.meadow_expand import seat_depth

        rendered = np.full((40, 60), 10.0, "f4")
        rendered[10:30, 10:20] = 4.0  # animal
        hole = np.zeros((40, 60), bool)
        hole[10:30, 20:40] = True
        rendered[hole] = np.nan
        aligned = np.full((40, 60), 10.0, "f4") * 1.06  # globally fitted, 6% too far
        seated = seat_depth(aligned, rendered, hole)
        # The hole meets the ground on its far side and stays far from the animal's depth.
        self.assertAlmostEqual(float(seated[20, 39]), 10.0, delta=0.15)
        self.assertGreater(float(seated[20, 20]), 9.0)
        np.testing.assert_array_equal(seated[~hole], aligned[~hole])


if __name__ == "__main__":
    unittest.main()
