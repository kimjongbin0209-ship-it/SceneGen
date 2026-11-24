import unittest

import numpy as np
import torch

from reconstruction import harbor_camera_coverage as coverage
from reconstruction.harbor_dense_capture import DIRECTIONS, SIZE, plan
from reconstruction.harbor_dense_fusion import Bank, paired_stations
from reconstruction.harbor_dense_refine import zoom_target
from reconstruction.harbor_metric_depth import optical_view, pearson_loss
from reconstruction.town_geometry import camera_at


class DenseHarborTests(unittest.TestCase):
    def test_unique_cameras_and_frozen_holdout(self):
        import json

        from reconstruction.harbor_dense_capture import EVIDENCE

        rows = plan()
        positions = np.array([r["pose"][:2] for r in rows[::8]])
        holdout = json.loads((EVIDENCE / "pair.json").read_text())["heldout"]["pose"]
        self.assertEqual(len({r["seed"] for r in rows}), 1024)
        self.assertEqual(len(np.unique(positions, axis=0)), 128)
        self.assertGreater(np.linalg.norm(positions - holdout[:2], axis=1).min(), 0.85)
        self.assertTrue(
            all(
                coverage.walkable(
                    positions, json.loads(coverage.PLAN.read_text())["map"], 0.30
                )
            )
        )
        self.assertEqual(len(paired_stations(rows, 80)), 80)

    def test_zoomed_ground_truth_and_intrinsics(self):
        y, x = np.mgrid[:384, :512]
        z = (2 + x / 200 + y / 300).astype("f4")
        frame = {
            "rgb": np.repeat(x[..., None] % 255, 3, axis=-1).astype("u1"),
            "depth": z,
            "K": np.array([[443.0, 0, 255.5], [0, 443.0, 191.5], [0, 0, 1.0]]),
        }
        _, wide, kw = optical_view(frame, 0.78)
        _, tight, kt = optical_view(frame, 1.28)
        self.assertAlmostEqual(kt[0, 0] / kw[0, 0], 1.28 / 0.78)
        self.assertTrue(np.allclose(kt[:2, 2], kw[:2, 2]))
        self.assertLess(abs(float(wide[108, 192] - tight[108, 192])), 0.01)
        self.assertGreater(wide.max() - wide.min(), tight.max() - tight.min())

    def test_pearson_alone_cannot_set_metric_scale(self):
        x = torch.linspace(1.0, 8.0, 32).reshape(1, 1, 4, 8)
        y = 3 * x + 4
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[..., 0, 0] = False
        y[..., 0, 0] = torch.nan
        self.assertAlmostEqual(float(pearson_loss(x, y, mask)), 0.0, places=5)
        self.assertGreater(float((x[mask] - y[mask]).abs().mean()), 1.0)
        constant = torch.ones_like(x, requires_grad=True)
        loss = pearson_loss(constant, y, mask)
        loss.backward()
        self.assertTrue(torch.isfinite(constant.grad).all())
        self.assertEqual(float(loss.detach()), 0.0)

    def test_translated_plane_vote_and_wide_reprojection(self):
        bank = Bank.__new__(Bank)
        poses = [[0, z, i * 45.0] for z in (0.0, 1.0, 2.0) for i in range(DIRECTIONS)]
        bank.poses = np.asarray(poses)
        bank.centers = bank.poses[::DIRECTIONS, :2]
        bank.cameras = [camera_at(*p, size=SIZE) for p in poses]
        bank.color = []
        bank.metric = []
        bank.scales = []
        for c in bank.cameras:
            r = c.rays()
            direction = r[..., 0]
            dz = np.divide(
                7.0,
                direction,
                out=np.full_like(direction, 80.0),
                where=direction > 0.09,
            )
            bank.metric.append(dz.astype("f4"))
            bank.color.append(np.full((SIZE[1], SIZE[0], 3), 105, "u1"))
            bank.scales.append(1.0)
        xyz, _, _, _, _ = bank.candidates(
            0, bank.cameras[0], np.ones((SIZE[1], SIZE[0]), bool)
        )
        self.assertGreater(len(xyz), 100)
        self.assertLess(float(abs(xyz[:, 0] - 7).max()), 0.06)
        cam, z = zoom_target(bank, 0, 0.78)
        expected = 7 / cam.rays()[..., 0]
        valid = np.isfinite(z)
        self.assertGreater(valid.mean(), 0.75)
        self.assertLess(float(abs(z[valid] - expected[valid]).max()), 0.05)
