"""Publish the numbered camera map, paired SDXL captures, and three equal-budget renders."""

import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import harbor_camera_coverage as mapping
from . import lucid_world as lucid
from .gaussian_cpu import render
from .geometry import pixels_at
from .town import load_world
from .town_geometry import camera_at
from .town_viewer import encode_world, write_viewer

SRC = mapping.OUT
EVIDENCE = mapping.ROOT / "docs/experiment-04/evidence/warehouse-stereo"


def ground_depth_check(plan, schedule):
    cells = mapping.ground_cells(plan)
    points = np.column_stack((cells[:, 0], np.zeros(len(cells)), cells[:, 1]))
    groups = {}
    sampled = {}
    totals = {}
    for group, rows in [
        ("original", schedule["original"]),
        ("with_pair", schedule["pair"]),
        ("expanded", schedule["added"]),
    ]:
        for row in rows:
            name = row["id"]
            p = row["pose"]
            path = (
                (mapping.BASE / "map-first-da2/frames" / name / "depth.npz")
                if group == "original"
                else SRC / (name + "-depth.npz")
            )
            with np.load(path) as f:
                depth = f["raw"]
            cam = camera_at(*p, size=depth.shape[1::-1])
            uv, z = cam.project(points)
            pix, inside = pixels_at(uv, cam)
            d, m = mapping.sight(np.array(p[:2]), cells, plan, schedule["range_m"])
            seen = mapping.view(d, m, p[2]) & inside
            sample = depth[pix[:, 1], pix[:, 0]]
            sampled[name] = np.where(seen, sample, np.nan).astype("f4")
            match = seen & (abs(z - sample) <= np.maximum(0.3, 0.2 * z))
            groups.setdefault(tuple(p[:2]), np.zeros(len(z), bool))[:] |= match
        found = np.sum(list(groups.values()), axis=0)
        totals[group] = {
            "once": int((found >= 1).sum()),
            "twice": int((found >= 2).sum()),
        }
    np.savez_compressed(EVIDENCE / "ground-samples.npz", cells=cells, **sampled)
    return totals


def publish():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    src = SRC
    root = src.parent
    cfg = json.loads((src / "pair.json").read_text())
    schedule = json.loads((src / "coverage.json").read_text())
    layout = json.loads(mapping.PLAN.read_text())["map"]
    datasets = schedule["pair"] + schedule["added"] + [cfg["heldout"]]
    results = json.loads((src / "budget-protected/ablation.json").read_text())
    coverage = ground_depth_check(layout, schedule)
    (EVIDENCE / "ground-depth.json").write_text(json.dumps(coverage, indent=2) + "\n")
    for file in [
        "anchor.npz",
        "coverage.json",
        "coverage.png",
        "pair.json",
        "guards.json",
        "guards.npz",
        "side-seam.json",
    ]:
        shutil.copyfile(src / file, EVIDENCE / file)
    for name in (r["id"] for r in datasets):
        for suffix in [".npz", "-depth.npz"]:
            shutil.copyfile(src / (name + suffix), EVIDENCE / (name + suffix))
    for path in [
        src / "evaluated/results.json",
        src / "evaluated/matches.npz",
        src / "budget-protected/ablation.json",
        src / "budget-protected/selections.npz",
        root / "foreground-proposal.npz",
        root / "checkpoints.json",
    ]:
        shutil.copyfile(path, EVIDENCE / path.name)
    shutil.copyfile(src / "budget/ablation.json", EVIDENCE / "local-ablation.json")
    shutil.copyfile(
        src / "budget-hidden/ablation.json", EVIDENCE / "hidden-ablation.json"
    )
    x0, z0, x1, z1 = layout["ground_bounds_m"]
    path_img = (EVIDENCE / "coverage.png").name
    options = []
    for row in datasets:
        name = row["id"]
        with (
            np.load(src / (name + ".npz")) as f,
            np.load(src / (name + "-depth.npz")) as depth,
        ):
            rgb = f["rgb"]
            edit = f["edit"]
            z = depth["z"]
            seed = int(f["seed"])
        expansion = EVIDENCE / "views"
        expansion.mkdir(exist_ok=True)
        cam = camera_at(*row["pose"], size=rgb.shape[1::-1])
        if not options:
            world = load_world(root / "foreground-proposal.npz")[0]
        for label, img in [
            ("sdxl", rgb),
            ("depth", lucid.preview_depth(z)),
            ("render", render(world, cam).rgb),
        ]:
            cv2.imwrite(
                str(expansion / (name + "-" + label + ".jpg")),
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 93],
            )

        def pin(p):
            return [(p[0] - x0) * 10, (z1 - p[1]) * 10]

        options.append(
            {
                "id": name,
                "pose": row["pose"],
                "xy": pin(row["pose"]),
                "role": row["view"],
                "edit": int(edit.sum()),
                "seed": seed,
            }
        )
    w = round((x1 - x0) * 10) + 1
    h = round((z1 - z0) * 10) + 1
    base = cv2.imread(str(EVIDENCE / path_img))[:, w:].copy()
    cv2.imwrite(str(EVIDENCE / "expanded-map.png"), base)
    template = Path(__file__).with_name("warehouse_gallery.html").read_text()
    (EVIDENCE / "index.html").write_text(
        template.replace("@@ROWS@@", json.dumps(options))
        .replace("@@WIDTH@@", str(w))
        .replace("@@HEIGHT@@", str(h))
    )
    for variant_dir, diagnostic_file in [
        (src / "budget", "local-diagnosis.json"),
        (src / "budget-protected", "diagnosis.json"),
    ]:
        # Report how much of the old facade was lost to the fixed-budget exchange.
        with (
            np.load(src / "anchor.npz") as a,
            np.load(variant_dir / "selections.npz") as sel,
        ):
            cam = camera_at(*a["pose"], size=a["rgb"].shape[1::-1])
            tol = np.maximum(0.12, 0.1 * a["depth"])

            def correct(g, cam=cam, tol=tol):
                obs = render(g, cam)
                return (
                    a["region"] & obs.supported & (abs(obs.depth - a["depth"]) <= tol)
                )

            old = correct(world)
            retained = np.ones(len(world), bool)
            retained[sel["donors"]] = False
            diagnosis = {
                "after_removal_only": int(correct(world.take(retained)).sum()),
                "variants": {},
            }
            for name in results["variants"]:
                g = load_world(variant_dir / (name + ".npz"))[0]
                ok = correct(g)
                entry = {
                    "new_matches": int((~old & ok).sum()),
                    "lost_matches": int((old & ~ok).sum()),
                }
                if name in sel.files:
                    n = len(sel[name])
                    xyz = g.means[-n:] if n else g.means[:0]
                    uv, z = cam.project(xyz)
                    xy, _ = pixels_at(uv, cam)
                    x, y = xy.T
                    ref = a["depth"][y, x]
                    margin = tol[y, x]
                    entry.update(
                        selected_near=int((z < ref - margin).sum()),
                        selected_agree=int((abs(z - ref) <= margin).sum()),
                        selected_far=int((z > ref + margin).sum()),
                    )
                diagnosis["variants"][name] = entry
        (EVIDENCE / diagnostic_file).write_text(json.dumps(diagnosis, indent=2) + "\n")
    payload = json.loads(
        re.search(
            r'<script type="application/json" id="town-data">(.*?)</script>',
            (root / "viewer.html").read_text(),
            re.DOTALL,
        )[1]
    )
    payload.update(
        stations=[[r["id"], r["pose"]] for r in schedule["original"] + datasets],
        initialStation="C14-02",
        stationLinks=True,
        referenceGallery="index.html",
        initialScene="existing",
        title="항구 · 창고 모서리 비교",
        sceneLabels={
            "existing": "기준 월드 46.7%",
            "single_depth": "기존 단안 깊이 융합",
            "multi_depth": "다중 시점 깊이",
            "corner_density": "깊이와 모서리 밀도",
        },
        scenes={},
    )
    for name in results["variants"]:
        payload["scenes"][name] = encode_world(
            src / "budget-protected" / (name + ".npz")
        )
    write_viewer(payload, EVIDENCE / "viewer.html")
    # Expose this protocol from the existing local walk gallery and renderer.
    for path in [root / "index.html", mapping.BASE / "index.html"]:
        rel = Path(os.path.relpath(EVIDENCE / "index.html", path.parent)).as_posix()
        html = path.read_text()
        if "data-warehouse-map" not in html:
            path.write_text(
                html.replace(
                    "<nav>",
                    f'<nav><a data-warehouse-map href="{rel}">확장 카메라 지도 · 창고 비교</a>',
                    1,
                )
            )
    figures(src, cfg)
    print("map depth consistency", coverage, diagnosis)


def figures(src, cfg):
    def label(img, title):
        tile = cv2.copyMakeBorder(
            img, 24, 2, 2, 2, cv2.BORDER_CONSTANT, value=(245, 245, 240)
        )
        cv2.putText(
            tile,
            title,
            (7, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (42, 51, 47),
            1,
            cv2.LINE_AA,
        )
        return tile

    captures = []
    line = np.array(json.loads((src / "side-seam.json").read_text())["vertices"], "i4")
    for r in cfg["pair"] + [cfg["heldout"]]:
        with np.load(src / (r["id"] + ".npz")) as f:
            img = cv2.cvtColor(f["rgb"], cv2.COLOR_RGB2BGR)
            contours = cv2.findContours(
                f["edit"].astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            cv2.drawContours(img, contours, -1, (0, 153, 255), 1)
            if r == cfg["heldout"]:
                cv2.polylines(img, [line], False, (255, 255, 90), 1)
            captures.append(label(img, r["id"]))
    cv2.imwrite(str(EVIDENCE / "captures.png"), np.hstack(captures))
    strips = []
    for tag, crop in [("warehouse", (0, 98, 168, 174)), ("side", (119, 95, 287, 171))]:
        x0, y0, x1, y1 = crop
        panels = []
        for variant, title in [
            ("existing", "Before"),
            ("single_depth", "Single-view depth"),
            ("multi_depth", "Multi-view depth"),
            ("corner_density", "Edge-weighted density"),
        ]:
            img = cv2.imread(
                str(src / "budget-protected" / (variant + "-" + tag + ".png"))
            )[y0:y1, x0:x1]
            panels.append(label(cv2.resize(img, None, fx=1.5, fy=1.5), title))
        strips.append(np.hstack(panels))
    cv2.imwrite(str(EVIDENCE / "renders.png"), np.vstack(strips))


if __name__ == "__main__":
    publish()
