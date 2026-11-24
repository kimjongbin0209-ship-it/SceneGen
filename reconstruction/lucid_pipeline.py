"""Run the map design, posed RGB-D generation, shared reconstruction and Gaussian bake."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .bundle import digest
from .harbor_third_view import PLAN, ROOT


def run(plan, dest, compare_sequential=False, add_da2=False, station_first=False):
    plan = plan.resolve()
    dest = dest.resolve()
    env = {**os.environ, "LUCID_MAP_PLAN": str(plan), "LUCID_MAP_OUTPUT": str(dest)}

    def stage(module, *args):
        subprocess.run(
            [sys.executable, "-m", "reconstruction." + module, *args],
            env=env,
            check=True,
        )

    cams = dest / "cameras.json"
    if cams.exists() and json.loads(cams.read_text())["plan_sha256"] != digest(plan):
        raise ValueError(
            "This output belongs to a different map; supply a new output directory."
        )
    overview = dest / "overview.json"
    if not overview.exists():
        stage("lucid_map")
    metadata = json.loads(overview.read_text())
    if metadata["inputs_sha256"] != digest(cams):
        raise ValueError("Map/camera manifest changed")
    if "roof_details" not in metadata:
        stage("lucid_overview_details")
    if json.loads(overview.read_text())["image_sha256"] != digest(
        dest / "overview.png"
    ):
        raise ValueError("Shared map image changed")
    stage("lucid_map_first", "paint")
    stage("lucid_map_first", "depth")
    stage("lucid_reference_fusion")
    if compare_sequential:
        stage("lucid_world")
        stage("lucid_bake")
        stage("lucid_export")
    if add_da2 or station_first:
        stage("lucid_da2", "harbor", "--device", "mps")
        stage("lucid_reference_fusion", "--root", str(dest / "map-first-da2"))
        stage("lucid_export", "--da2")
        if plan == PLAN.resolve():
            stage("lucid_da2_eval")
    stage("lucid_export", "--map-first")
    if station_first:
        stage("lucid_station_world", "local")
        stage("lucid_station_eval", "local")
        stage("lucid_station_world", "walk")
        stage("lucid_station_revisit")
        if plan == PLAN.resolve():
            stage("lucid_station_occluder")
        stage("lucid_station_eval", "fit")
        stage("lucid_station_eval", "export")
        if (
            plan == PLAN.resolve()
            and (dest / "map-first-da2/hypersim/Outdoor/model.json").is_file()
        ):
            stage("lucid_station_benchmark")
            stage("lucid_station_novel_bench")
            if (dest / "map-first-da2/hypersim/Indoor/model.json").is_file():
                stage("lucid_station_novel_bench", "--domain", "Indoor")
    if not (dest / "world.npz").exists():
        page = "station-first/index.html" if station_first else "map-first/index.html"
        (dest / "index.html").write_text(
            f'<meta charset="utf-8"><meta http-equiv="refresh" content="0;url={page}"><a href="{page}">카메라별 경관과 3D 월드</a>'
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--add-da2",
        action="store_true",
        help="also reconstruct the same RGB bank with metric outdoor Depth Anything V2",
    )
    p.add_argument(
        "--station-first",
        action="store_true",
        help="align all directions at each station and expand one connected world using masked SDXL",
    )
    p.add_argument(
        "--compare-sequential",
        action="store_true",
        help="also generate the LucidDreamer-style sequential comparison",
    )
    args = p.parse_args()
    run(
        args.plan,
        args.output
        or ROOT
        / (
            "harbor-lucid-map"
            if args.plan.resolve() == PLAN.resolve()
            else args.plan.stem + "-lucid"
        ),
        args.compare_sequential,
        args.add_da2,
        args.station_first,
    )
