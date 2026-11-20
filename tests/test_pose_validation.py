from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import cv2
import numpy as np

from pose_validation.__main__ import connect_route
from pose_validation.datasets import Frame, Scene, open_dl3dv, re10k_frames
from pose_validation.geometry import LinkVerifier, View, evaluate_triplet, project


def fixture_view(x):
    intrinsic = np.array([[300, 0, 319.5], [0, 300, 179.5], [0, 0, 1.]])
    extrinsic = np.column_stack((np.eye(3), [-x, 0, 0]))
    frame = Frame(str(x), "image.png", intrinsic, extrinsic, (640, 360))
    return View(frame, intrinsic, frame.image_size, np.empty((0, 2)), None)


def fixture_points(view):
    centers = np.array([(x * 80 + 40, y * 60 + 30) for y in range(6) for x in range(8)])
    pixels = np.concatenate((centers - [4, 5], centers + [4, 5]), axis=0)
    camera = np.linalg.solve(view.intrinsic, np.column_stack((pixels, np.ones(len(pixels)))).T).T
    return camera * np.linspace(3.0, 4.5, len(pixels))[:, None]


class PoseValidationTests(unittest.TestCase):
    def test_target_outliers_are_included_in_reprojection_statistics(self):
        source, target, support = fixture_view(0), fixture_view(0.15), fixture_view(0.4)
        points = fixture_points(source)
        observations = [project(view, points)[0] for view in (source, target, support)]
        exact, source_rank = evaluate_triplet(source, target, support, *observations)
        self.assertTrue(exact["passed"])
        self.assertEqual(exact["shared_tracks"], 96)
        self.assertLess(exact["p90_px"], 1e-8)

        observations[1][:24, 0] += 13
        shifted, shifted_rank = evaluate_triplet(source, target, support, *observations)
        self.assertFalse(shifted["passed"])
        self.assertIn("reprojection", shifted["failures"])
        self.assertEqual(shifted["tested_tracks"], 96)
        self.assertEqual(shifted["shared_tracks"], 72)
        self.assertAlmostEqual(shifted["p90_px"], 13)
        self.assertEqual(shifted_rank, source_rank)

    def test_same_camera_center_has_no_triangulation_support(self):
        source, target = fixture_view(0), fixture_view(0.1)
        points = fixture_points(source)
        observations = [project(view, points)[0] for view in (source, target, source)]
        metrics, _ = evaluate_triplet(source, target, source, *observations)
        self.assertFalse(metrics["passed"])
        self.assertEqual(metrics["eligible_tracks"], 0)
        self.assertIsNone(metrics["p90_px"])

    def test_re10k_c2w_keeps_the_center_after_inversion(self):
        c2w = [[0, 0, 1, 2], [0, 1, 0, 3], [-1, 0, 0, 4], [0, 0, 0, 1]]
        images = [{
            "frame_name": "00000", "file_path": "images/00000.png",
            "transform_matrix": c2w, "fl_x": 300, "fl_y": 300,
            "cx": 319.5, "cy": 179.5, "w": 640, "h": 360,
        }]
        frame = re10k_frames({"frames": images})[0]
        np.testing.assert_allclose(frame.center, [2, 3, 4])
        camera_point = frame.world_to_camera @ [3, 3, 4, 1]
        np.testing.assert_allclose(camera_point, [0, 0, 1])

    def test_dl3dv_downsampled_images_use_scaled_colmap_intrinsics(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "gaussian_splat/sparse/0"
            photos = root / "gaussian_splat/images_4"
            model.mkdir(parents=True)
            photos.mkdir(parents=True)
            (model / "cameras.txt").write_text("1 PINHOLE 2560 1440 1200 1240 1280 720\n")
            (model / "images.txt").write_text("1 1 0 0 0 -0.5 0 0 1 frame_00001.png\n\n")
            cv2.imwrite(str(photos / "frame_00001.png"), np.zeros((360, 640), dtype=np.uint8))
            scene = open_dl3dv(root)
            gray, intrinsic, mask = scene.load_frame(0, 640)
            self.assertEqual(gray.shape, (360, 640))
            self.assertIsNone(mask)
            np.testing.assert_allclose(scene.frames[0].center, [0.5, 0, 0])
            np.testing.assert_allclose(intrinsic, [[300, 0, 319.5], [0, 310, 179.5], [0, 0, 1]])

    def test_dl3dv_480p_transforms_keep_intrinsics_and_flip_opengl_camera_axes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            photos = root / "images_8"
            photos.mkdir()
            cv2.imwrite(str(photos / "frame_00001.png"), np.zeros((270, 480), dtype=np.uint8))
            c2w = np.eye(4)
            c2w[:3, 3] = [2, 3, 4]
            (root / "transforms.json").write_text(json.dumps({
                "w": 3840, "h": 2160, "fl_x": 1920, "fl_y": 1880,
                "cx": 1920, "cy": 1080, "camera_model": "OPENCV",
                "frames": [{"file_path": "images/frame_00001.png", "transform_matrix": c2w.tolist()}],
            }))
            scene = open_dl3dv(root)
            gray, intrinsic, mask = scene.load_frame(0, 480)
            self.assertEqual(gray.shape, (270, 480))
            self.assertIsNone(mask)
            np.testing.assert_allclose(scene.frames[0].center, [2, 3, 4])
            np.testing.assert_allclose(scene.frames[0].world_to_camera @ [2, 3, 3, 1], [0, 0, 1])
            np.testing.assert_allclose(intrinsic, [[240, 0, 239.5], [0, 235, 134.5], [0, 0, 1]])

    def test_route_adds_bridge_only_when_it_resolves_the_gap(self):
        def verify(first, last):
            passed = (first, last) in {(0, 4), (4, 8), (8, 16)}
            return {"source": first, "target": last, "passed": passed,
                    "failures": [] if passed else ["overlap"]}

        links, attempts = connect_route([0, 8, 16], verify)
        self.assertEqual([(edge["source"], edge["target"]) for edge in links],
                         [(0, 4), (4, 8), (8, 16)])
        self.assertFalse(attempts[0]["passed"])

    def test_lateral_selection_prefers_motion_among_supported_cameras(self):
        frames = [fixture_view(x).frame for x in (0, 0.1, 0.2, 0.4, 2)]
        scene = Scene(frames, lambda _: b"")
        ranks = {1: (True, 17, 90), 3: (True, 17, 70), 4: (False, 17, 55)}
        verifier = LinkVerifier(scene, 2)
        verifier.triplet = lambda source, target, support: ({}, ranks[support])
        self.assertEqual(verifier.verify(0, 2)["support"], 1)

        lateral = LinkVerifier(scene, 2, prefer_lateral=True)
        lateral.triplet = verifier.triplet
        chosen = lateral.verify(0, 2)
        self.assertEqual(chosen["support"], 3)
        np.testing.assert_allclose(chosen["support_displacement_in_source_camera"], [0.4, 0, 0])


if __name__ == "__main__":
    unittest.main()
