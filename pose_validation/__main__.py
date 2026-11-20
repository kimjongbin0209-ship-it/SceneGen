"""Plan and validate a camera route at the agreed experiment 1 thresholds."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from tarfile import TarError
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .datasets import open_dl3dv, open_re10k
from .geometry import (
    GRID_COLUMNS, GRID_ROWS, LONG_EDGE, MEDIAN_LIMIT_PX, MIN_OCCUPIED_CELLS,
    MIN_POSITIVE_DEPTH_FRACTION, MIN_SHARED_TRACKS, MIN_TRIANGULATION_ANGLE, P90_LIMIT_PX,
    LinkVerifier,
)


def connect_route(anchors, verify_link):
    """Retain the requested anchors and add bridges that resolve a weak overlap."""
    attempts = {}

    def assess(first, last):
        key = (first, last)
        if key not in attempts:
            attempts[key] = verify_link(first, last)
        return attempts[key]

    def connect(first, last):
        direct = assess(first, last)
        weak_overlap = {"overlap", "shared_tracks"}.intersection(direct["failures"])
        if direct["passed"] or last - first < 2 or not weak_overlap:
            return [direct]
        middle = (first + last) // 2
        bridged = connect(first, middle) + connect(middle, last)
        return bridged if all(edge["passed"] for edge in bridged) else [direct]

    route = []
    for first, last in zip(anchors, anchors[1:]):
        route.extend(connect(first, last))
    return route, list(attempts.values())


def evaluate(scene, specification, stride, extra_landmarks, prefer_lateral=False):
    names = {frame.name: i for i, frame in enumerate(scene.frames)}
    if len(scene.frames) < 3 or len(names) != len(scene.frames):
        raise ValueError("The scene needs at least three frames with unique names.")
    landmarks = specification["landmarks"] + extra_landmarks
    missing = set(landmarks).difference(names)
    if missing:
        raise ValueError(f"Missing requested landmark frames: {', '.join(sorted(missing))}")
    anchors = sorted({*range(0, len(names), stride), len(names) - 1, *(names[name] for name in landmarks)})
    verifier = LinkVerifier(scene, stride, prefer_lateral=prefer_lateral)
    links, attempts = connect_route(anchors, verifier.verify)
    main = [links[0]["source"], *(link["target"] for link in links)]
    supporting = sorted({link["support"] for link in links if link["passed"]})
    passed = all(link["passed"] for link in links)

    def describe_link(link):
        return {
            **link,
            "source_frame": scene.frames[link["source"]].name,
            "target_frame": scene.frames[link["target"]].name,
            "support_frame": scene.frames[link["support"]].name,
        }

    def describe_camera(index):
        view = verifier.view(index)
        return {
            "index": index,
            "frame": view.frame.name,
            "image_path": view.frame.image_path,
            "image_size": view.size,
            "intrinsic": view.intrinsic.tolist(),
            "world_to_camera": view.extrinsic.tolist(),
            "camera_center": view.frame.center.tolist(),
        }

    return {
        "scene": specification,
        **({"support_selection": "prefer_lateral"} if prefer_lateral else {}),
        "passed": passed,
        "input_frames": len(scene.frames),
        "camera_coordinates": "OpenCV world-to-camera; scene translation in the supplied SfM scale",
        "runtime": {"numpy": np.__version__, "opencv": cv2.__version__},
        "thresholds": {
            "long_edge_px": LONG_EDGE,
            "median_px_max": MEDIAN_LIMIT_PX,
            "p90_px_max": P90_LIMIT_PX,
            "triangulation_angle_deg_min": MIN_TRIANGULATION_ANGLE,
            "positive_depth_fraction_min": MIN_POSITIVE_DEPTH_FRACTION,
            "shared_tracks_min": MIN_SHARED_TRACKS,
            "grid": [GRID_COLUMNS, GRID_ROWS],
            "occupied_cells_per_view_min": MIN_OCCUPIED_CELLS,
        },
        "regular_anchor_interval": stride,
        "explicit_landmarks": landmarks,
        "initial_anchors": anchors,
        "main_indices": main,
        "inserted_bridge_indices": sorted(set(main).difference(anchors)),
        "support_indices": supporting,
        "validated_pose_indices": sorted(set(main).union(supporting)) if passed else None,
        "links": [describe_link(link) for link in links],
        "attempted_links": [describe_link(link) for link in attempts],
        "cameras": [describe_camera(index) for index in sorted(set(main).union(supporting))],
    }


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run():
    scenes = json.loads(Path(__file__).with_name("scenes.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=scenes)
    parser.add_argument("input", type=Path, help="RE10K scene tar/directory or the DL3DV hash directory")
    parser.add_argument("output", type=Path, help="JSON report path")
    parser.add_argument("--landmarks", nargs="+", default=[], help="Additional required frame names")
    parser.add_argument("--step", type=int, default=24, help="Initial interval between main frames")
    parser.add_argument("--prefer-lateral", action="store_true",
                        help="Prefer sideways motion among auxiliary views with enough shared support")
    args = parser.parse_args()
    if args.step < 2:
        parser.error("--step must be at least 2")
    specification = scenes[args.scene]

    cv2.setNumThreads(2)
    try:
        if specification["dataset"] == "re10k":
            opened = open_re10k(args.input, specification["id"])
        else:
            if args.input.name != specification["id"]:
                raise ValueError(f"Expected the DL3DV scene directory {specification['id']}")
            opened = nullcontext(open_dl3dv(args.input))
        with opened as scene:
            report = evaluate(scene, specification, args.step, args.landmarks, args.prefer_lateral)
    except (ValueError, KeyError, OSError, TarError, cv2.error) as error:
        parser.exit(1, f"Cannot validate {args.scene}: {error}\n")
    write_report(args.output, report)
    passed_links = sum(link["passed"] for link in report["links"])
    total_links = len(report["links"])
    print(f"{args.scene}: {passed_links}/{total_links} links passed; {args.output}")
    for link in report["links"]:
        if not link["passed"]:
            print(f"  {link['source_frame']} -> {link['target_frame']}: {', '.join(link['failures'])}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(run())
