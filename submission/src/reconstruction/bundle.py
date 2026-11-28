"""Load the frozen room, reference cameras, and independent inspection cameras."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import cv2
import numpy as np

from pose_selection.maps import CELL_METERS, Pose, load_layouts
from .geometry import Camera


ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "docs/experiment-01/evidence/bedroom-9view-approach-support-frozen-plan.json"
LAYOUTS = ROOT / "pose_selection/layouts.json"
ARM = "approach_support_reselected"
ORDER = ("M1", "C1", "M2", "C2", "M3", "C3", "M4", "C4", "M5")


def digest(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            hasher.update(block)
    return hasher.hexdigest()


@dataclass(frozen=True)
class View:
    id: str
    camera: Camera
    rgb: Path
    depth: Path

    def read_rgb(self):
        bgr = cv2.imread(str(self.rgb))
        if bgr is None or bgr.shape != (self.camera.height, self.camera.width, 3):
            raise ValueError(f"Incorrect RGB for {self.id}.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def read_inspection_depth(self):
        depth = np.load(self.depth, allow_pickle=False)
        if depth.shape != (self.camera.height, self.camera.width) or not (np.isfinite(depth) & (depth > 0)).all():
            raise ValueError(f"Incorrect metric depth for inspection camera {self.id}.")
        return depth


def load_bundle(path):
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    plan = json.loads(FROZEN.read_text())
    integrity = json.loads((path / "coordinate-check.json").read_text())
    if (digest(manifest_path) != integrity["manifest_sha256"] or digest(FROZEN) != manifest["source_plan_sha256"]
            or manifest["source_plan_arm"] != ARM or digest(LAYOUTS) != manifest["layout_manifest_sha256"]):
        raise ValueError("Bundle does not match the confirmed input and layout evidence.")
    if (manifest["layout_id"] != plan["layout_id"] or manifest["cell_size_m"] != CELL_METERS
            or manifest["intrinsic"] != plan["intrinsic"] or manifest["image_size_px"] != [640, 480]):
        raise ValueError("Camera intrinsics, metric grid or layout are inconsistent.")
    layout = next(layout for layout in load_layouts(LAYOUTS) if layout.id == plan["layout_id"])
    frozen = plan["plans"][ARM]
    matrix = np.asarray(manifest["intrinsic"])
    refs, inspection, all_poses = [], [], set()
    for item, file_digest in zip(manifest["views"], integrity["views"], strict=True):
        name, split = item["id"], item["split"]
        if split not in ("references", "inspection") or file_digest["id"] != name or file_digest["split"] != split:
            raise ValueError("Inconsistent view record.")
        pose = Pose(item["x_cells"], item["z_cells"], item["yaw_deg"])
        if pose in all_poses or not layout.eligible(pose.position):
            raise ValueError(f"Invalid or duplicate pose {name}.")
        all_poses.add(pose)
        extrinsic = np.asarray(item["world_to_camera_m"])
        np.testing.assert_allclose(pose.world_to_camera, extrinsic, rtol=0, atol=2e-13)
        camera = Camera(pose, matrix, 640, 480, extrinsic)
        if split == "references" and any(item[key] != value for key, value in frozen[name].items()):
            raise ValueError(f"Reference camera {name} differs from the confirmed plan.")
        rgb = (path / item["rgb_png"]).resolve()
        depth = (path / item["axial_depth_m_npy"]).resolve()
        if not (rgb.is_relative_to(path.resolve()) and depth.is_relative_to(path.resolve())):
            raise ValueError(f"View {name} points outside the input bundle.")
        if digest(rgb) != file_digest["rgb_sha256"] or digest(depth) != file_digest["depth_sha256"]:
            raise ValueError(f"Recorded assets have changed for {name}.")
        (refs if split == "references" else inspection).append(View(name, camera, rgb, depth))
    if tuple(view.id for view in refs) != ORDER or tuple(view.id for view in inspection) != ("E1", "E2", "E3", "E4"):
        raise ValueError("Expected the fixed 9 references in acquisition order and 4 inspection views.")
    return layout, refs, inspection, manifest_path
