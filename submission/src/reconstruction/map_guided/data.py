"""Build supervised training examples from annotations and registered RGB-D pairs."""

from dataclasses import asdict
import json
from os.path import relpath

import cv2
import numpy as np

from .conditions import Condition, reproject
from .layout import Grounding, MAX_LANDMARKS, MapView, camera_from_record, identifier, read_map
from ..bundle import digest
from ..completion import save_rgb
from pose_validation.__main__ import write_report

HYPERSIM_Z_TO_Y = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def rgb_from(path, camera=None):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise OSError(f"Could not read {path}.")
    if camera is not None and image.shape[:2] != (camera.height, camera.width):
        raise ValueError(f"RGB does not match the recorded camera for {path}.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def split_check(rows):
    assigned = {}
    seen = set()
    for row in rows:
        name, split, scene = identifier(row["id"]), row["split"], row["scene"]
        if split not in {"train", "dev", "test"} or not scene or name in seen:
            raise ValueError(f"Invalid split, scene or repeated sample {name}.")
        if assigned.setdefault(scene, split) != split:
            raise ValueError(f"Scene {scene} occurs in multiple splits.")
        seen.add(name)
    return rows


def read_manifest(path):
    rows = json.loads(path.read_text())["samples"]
    return split_check(rows)


def groundings(row):
    return tuple(Grounding(item["phrase"], tuple(item["box"]), item.get("id", ""))
                 for item in row.get("grounding", ())[:MAX_LANDMARKS])


def coco_manifest(specification, output):
    """Pair COCO's own captions with category phrase and XYXY box supervision."""
    root = specification.parent
    spec = json.loads(specification.read_text())
    rows, sources = [], []
    for part in spec["splits"]:
        instances_path = root / part["instances"]
        captions_path = root / part["captions"]
        instances = json.loads(instances_path.read_text())
        captions = json.loads(captions_path.read_text())["annotations"]
        categories = {row["id"]: row["name"] for row in instances["categories"]}
        images = {row["id"]: row for row in instances["images"]}
        prompts, boxes = {}, {}
        for caption in sorted(captions, key=lambda row: row["id"]):
            prompts.setdefault(caption["image_id"], caption["caption"])
        for item in instances["annotations"]:
            if item.get("iscrowd", 0):
                continue
            iid = item["image_id"]
            w, h = images[iid]["width"], images[iid]["height"]
            x, y, bw, bh = item["bbox"]
            box = (max(x, 0) / w, max(y, 0) / h, min(x + bw, w) / w, min(y + bh, h) / h)
            if box[0] < box[2] and box[1] < box[3]:
                score = (box[2] - box[0]) * (box[3] - box[1])
                boxes.setdefault(iid, []).append((score, item["id"], Grounding(categories[item["category_id"]], box)))
        for iid in sorted(prompts.keys() & boxes.keys()):
            entries = sorted(boxes[iid], key=lambda item: (-item[0], item[1]))[:MAX_LANDMARKS]
            image = root / part["images"] / images[iid]["file_name"]
            name = f"coco-{iid}"
            rows.append({"id": name, "scene": name, "split": part["split"], "prompt": prompts[iid],
                         "target_rgb": relpath(image, output), "grounding": [asdict(item[2]) for item in entries]})
        sources.append({"split": part["split"], "instances_sha256": digest(instances_path),
                        "captions_sha256": digest(captions_path)})
    split_check(rows)
    if not rows:
        raise ValueError("No COCO images with both captions and bounding boxes.")
    output.mkdir(parents=True, exist_ok=False)
    write_report(output / "manifest.json", {"dataset": "COCO", "sources": sources, "samples": rows})


def write_pair(output, row, target_rgb, target, projected, source_rgb, source, sources):
    name = row["id"]
    paths = {}
    for kind, (depth, confidence) in sources.items():
        guide = reproject(source_rgb, depth, source, target, confidence)
        path = f"{name}-{kind}.npz"
        np.savez_compressed(output / path, **Condition(guide, projected).arrays())
        paths[kind] = path
    target_path = f"{name}-target.png"
    save_rgb(output / target_path, target_rgb)
    return row | {"target_rgb": target_path, "geometry": paths,
                  "grounding": [asdict(entry) for entry in projected.grounding]}


def prepare_pairs(specification, output):
    root = specification.parent
    rows = split_check(json.loads(specification.read_text())["pairs"])
    output.mkdir(parents=True, exist_ok=False)
    prepared = []
    for row in rows:
        source, target = (camera_from_record(row[key]["camera"]) for key in ("source", "target"))
        src, dst = row["source"], row["target"]
        sources = {}
        for kind, key in (("gt", "depth"), ("da3", "da3_depth")):
            if key not in src:
                continue
            depth = np.load(root / src[key], allow_pickle=False).astype(np.float32)
            if depth.shape != (source.height, source.width):
                raise ValueError(f"Source depth shape mismatch for {row['id']}.")
            sources[kind] = depth, None
        if not sources:
            raise ValueError(f"Source RGB-D required for {row['id']}.")
        layout = read_map(root / row["map"]) if "map" in row else None
        metadata = {field: row[field] for field in ("id", "scene", "split", "prompt")}
        projected = layout.project(target) if layout else MapView.empty((target.height, target.width))
        prepared.append(write_pair(output, metadata, rgb_from(root / dst["rgb"], target), target, projected,
                                   rgb_from(root / src["rgb"], source), source, sources))
    write_report(output / "manifest.json", {"source_manifest_sha256": digest(specification), "samples": prepared})


def hypersim_frame(path):
    with np.load(path, allow_pickle=False) as arrays:
        # Hypersim's world is Z-up. Use a proper rotation to the map's Y-up world.
        c2w = arrays["c2w"].copy()
        c2w[:3] = HYPERSIM_Z_TO_Y @ c2w[:3]
        rgb = arrays["rgb"]
        h, w = rgb.shape[:2]
        record = {"size_px": [w, h], "intrinsic": arrays["K"], "world_to_camera": np.linalg.inv(c2w)[:3]}
        return camera_from_record(record), rgb, arrays["depth"]


def prepare_hypersim(root, output, *, layouts=None, da3=None):
    """Reuse the existing Hypersim frame cache and preserve its official scene split."""
    metadata = sorted(root.glob("*/camera.json"))
    if not metadata:
        raise ValueError(f"No cached Hypersim scenes under {root}.")
    scene_maps = {} if layouts is None else json.loads(layouts.read_text())
    estimator = None
    if da3 is not None:
        from .sdxl import DepthEstimator

        estimator = DepthEstimator(da3, offload=False)

    def load_frame(path, layout):
        camera, rgb, depth = hypersim_frame(path)
        sources = {"gt": (depth, None)}
        if estimator is not None:
            sources["da3"] = estimator(rgb, camera)
        projected = layout.project(camera) if layout else MapView.empty(depth.shape)
        return path, camera, rgb, sources, projected

    output.mkdir(parents=True, exist_ok=False)
    rows, provenance = [], []
    for path in metadata:
        info = json.loads(path.read_text())
        scene = identifier(info["scene"])
        split = {"train": "train", "val": "dev", "test": "test"}[info["split"]]
        layout = read_map(layouts.parent / scene_maps[scene]) if scene in scene_maps else None
        files = sorted(path.parent.glob("[0-9][0-9][0-9][0-9].npz"))
        if len(files) < 2:
            raise ValueError(f"Need two or more registered frames for {scene}.")
        provenance.append({"scene": scene, "split": split, "source": info["source"],
                           "frames": {file.name: digest(file) for file in files}})
        left = load_frame(files[0], layout)
        for file in files[1:]:
            right = load_frame(file, layout)
            for (start, source, rgb, sources, _), (end, target, truth, _, projected) in ((left, right), (right, left)):
                row = {"id": f"{scene}-{start.stem}-{end.stem}", "scene": scene, "split": split,
                       "prompt": "A photograph of the same interior, with continuous surfaces and natural lighting."}
                rows.append(write_pair(output, row, truth, target, projected, rgb, source, sources))
            left = right
        print(f"{scene} ({split}): {2 * (len(files) - 1)} registered pairs", flush=True)
    write_report(output / "manifest.json", {"dataset": "Hypersim", "sources": provenance, "samples": split_check(rows),
                                           "da3": str(da3) if da3 is not None else None})
