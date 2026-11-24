import unittest
from dataclasses import replace

import numpy as np

from reconstruction import harbor_landmark_references as landmarks
from reconstruction import harbor_map_patrol as patrol
from reconstruction import harbor_patrol_routes as walking
from reconstruction import harbor_pose_cycle as cycle
from reconstruction.gaussian_cpu import render
from reconstruction.geometry import initialize
from reconstruction.harbor_outline_world import outline
from reconstruction.harbor_third_view import PLAN
from reconstruction.town_geometry import camera_at


class PatrolTests(unittest.TestCase):
    def test_library_backside_cannot_lock_front_only_observations(self):
        name, _, rect, _, views = next(iter(landmarks.catalog()))
        self.assertEqual(name, "library")
        center = (np.array(rect[:2]) + rect[2:]) / 2
        cam = patrol.camera(views[0][1])
        image = np.zeros((cam.height, cam.width, 3), np.uint8)
        base = initialize(cam, image, np.full(image.shape[:2], 5.0), 8, 1).take([0])
        indexed = replace(
            base.take([0] * len(views)),
            sources=(1 << np.arange(len(views))).astype(np.uint16),
        )
        rear = dict(views)["far-side"]
        prior = landmarks.same_side(indexed, views, rear, center)
        indexes = np.rint(np.log2(prior.sources)).astype(int)
        labels = {views[j][0] for j in indexes}
        self.assertFalse({"front", "pan"} & labels)
        self.assertTrue({"far-side", "far-side-pan", "rear-oblique"} <= labels)

    def test_routes_cover_every_station_without_crossing_buildings_or_water(self):
        plan = patrol.read(PLAN)
        layout = outline(plan)
        sites, _, radius = patrol.stations(plan)
        paths = walking.routes(plan)
        self.assertEqual(
            sorted(s for s, _ in sites),
            sorted(s for route in paths for s in route["visits"]),
        )
        self.assertLessEqual(radius, 9)
        self.assertGreater(len(paths), 1)
        for route in paths:
            for a, b in zip(route["path"], route["path"][1:]):
                self.assertGreater(b[0], a[0])
                self.assertTrue(walking.segment(layout, a[1:3], b[1:3]))
        feedback = {(*p[:2], (p[2] + 45) % 360) for _, p in sites}
        for _, p in patrol.path_checks(plan, sites):
            self.assertNotIn((*p[:2], p[2] % 360), feedback)

    def test_guard_checks_splats_centered_outside_camera(self):
        cam = camera_at(0, 0, 0, size=(48, 32))
        shape = (cam.height, cam.width)
        cloud = initialize(
            cam, np.zeros((*shape, 3), np.uint8), np.full(shape, 3.0), 2, 1
        )
        obs = render(cloud, cam)
        patch = cloud.take([len(cloud) // 2])
        uv = np.array([-2.0, cam.height / 2, 1.0])
        ray = uv @ np.linalg.inv(cam.intrinsic).T @ cam.world_to_camera[:, :3]
        eye = patrol.optical_center(cam)
        near = replace(
            patch,
            means=(eye + ray * 1.2)[None, :],
            covars=(np.eye(3) * 0.04)[None, :, :],
        )
        far = replace(near, means=(eye + ray * 5)[None, :])
        self.assertEqual(len(cycle.conservative_guard(near, [(cam, obs)])), 0)
        self.assertEqual(len(cycle.conservative_guard(far, [(cam, obs)])), 1)
