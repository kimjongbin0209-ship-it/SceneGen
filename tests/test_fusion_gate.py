import unittest

import numpy as np

from reconstruction.hypersim_fusion import decision, summarize


class FusionGateTests(unittest.TestCase):
    def test_recall_includes_hidden_pixels_outside_edit(self):
        route = ("scene", 0)
        d = {
            "hidden": np.array([True, True, False]),
            "seen": np.array([False, False, True]),
            "truth": np.array([2.0, 2.0, 2.0]),
            "total_hidden": 10,
            "total_seen": 8,
        }
        scores = np.array([0.9, 0.1, 0.8])
        row = summarize({route: d}, {route: (np.array([2.1, 2.0, 1.5]), scores)}, 0.5)["scene"]
        self.assertEqual((row["recall"], row["precision"], row["foreground"]), (0.1, 1.0, 1))

    def test_extra_foreground_fails_even_with_high_precision_and_recall(self):
        base = {
            "fixed2": {"scene": {"recall": 0.25, "foreground": 4, "seen": 20000}},
            "fixed3": {"scene": {"recall": 0.28}},
        }
        row = {"recall": 0.4, "precision": 0.9, "foreground": 5, "hidden": 100, "accepted_hidden": 45}
        self.assertFalse(decision({"scene": row}, base)[0]["scene"])
        self.assertTrue(decision({"scene": {**row, "foreground": 4}}, base)[0]["scene"])
