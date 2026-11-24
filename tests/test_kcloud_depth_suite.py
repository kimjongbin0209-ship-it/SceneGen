import unittest

from reconstruction.harbor_kcloud_depth_suite import summarize


class KcloudDepthSummaryTests(unittest.TestCase):
    def test_scene_scores_are_frame_means_and_pixels_are_counts(self):
        frame = {"split": "test", "scene": "a", "zoom": 1.0, "arm": "metric"}
        rows = [
            {**frame, "pixels": 2, "scores": {"abs_rel": 0.25}},
            {**frame, "pixels": 6, "scores": {"abs_rel": 0.75}},
            {**frame, "scene": "b", "pixels": 1, "scores": {"abs_rel": 0.1}},
        ]
        a, b = summarize(rows)
        self.assertEqual((a["frames"], a["pixels"], a["abs_rel"]), (2, 8, 0.5))
        self.assertEqual((b["frames"], b["pixels"], b["abs_rel"]), (1, 1, 0.1))
