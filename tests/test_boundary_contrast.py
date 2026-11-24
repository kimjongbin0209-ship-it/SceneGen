import unittest
from unittest.mock import patch

import numpy as np

from reconstruction.hypersim_contrast_diagnosis import auc, replacement
from reconstruction.hypersim_contrast_eval import output
from reconstruction.hypersim_contrast_inputs import NAMES
from reconstruction.hypersim_contrast_train import boundary_pairs


class BoundaryContrastTests(unittest.TestCase):
    def test_exchange_contributions_sum_to_the_mean_score_gap(self):
        a = np.array([[0.1, 0.2], [0.2, 0.3]])
        b = np.array([[0.3, 0.6]])
        with patch("reconstruction.hypersim_contrast_diagnosis.learned.probability", lambda x, _: x.mean(1)):
            r = replacement(a, b, {"a": [0], "b": [1]}, None)
        self.assertAlmostEqual(r["contributions"]["a"], 0.075)
        self.assertAlmostEqual(r["contributions"]["b"], 0.175)
        self.assertAlmostEqual(auc(np.array([0.2, 0.6]), np.array([0.2, 0.4])), 0.625)

    def test_pair_mining_respects_position_and_prior_score(self):
        ids = np.array([0, 1, 2, 99])
        p = np.array([True, False, False, False])
        pairs = boundary_pairs(
            ids, p, ~p, np.array([0.95, 0.40, 0.91, 0.92]), (1, 100), 12, np.random.default_rng(17)
        )
        np.testing.assert_array_equal(pairs, [[0, 2]])

    def test_prior_points_survive_but_new_side_updates_require_visibility(self):
        ids = np.arange(3)
        shape = (1, 3)
        data = {
            "v": {"visibility": np.array([[0.1, 0.1, 0.95]])},
            "base": np.array([[4.0, np.nan, np.nan]]),
            "parent": np.array([[4.0, np.nan, np.nan]]),
            "banks": [],
            "w": {},
        }
        for name in NAMES:
            data["banks"].append({"ids": ids, "z": np.full(3, 5.0), "clear": np.ones(3)})
            data["w"][name] = np.column_stack([np.ones(3), np.zeros(3)])
        params = {
            "vis_model": "v",
            "wall_model": "w",
            "visible": 0.5,
            "quality": 0.5,
            "risk": 0.1,
            "retain_parent": True,
            "clear": 0.04,
        }
        result = output(data, params)
        self.assertEqual(result.shape, shape)
        np.testing.assert_allclose(result, [[4.0, np.nan, 5.0]], equal_nan=True)
