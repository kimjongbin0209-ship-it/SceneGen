"""Check measured camera centers and calibrated overlap in generated harbor headings."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .bundle import digest
from .harbor_dense_capture import DIRECTIONS, write_json
from .harbor_pose_rgbd import REFS, read_schedule, validate_reference
from .lucid_reference_fusion import mutual_matches


def compare(sift, matcher, warped, target, valid):
    def features(image):
        kp, ds = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), valid)
        return np.array([p.pt for p in kp]), ds

    a, da = features(warped)
    b, db = features(target)
    pairs = mutual_matches(da, db, matcher)
    if not pairs:
        return 0
    ia, ib = np.asarray(pairs).T
    return int((np.linalg.norm(a[ia] - b[ib], axis=1) <= 3).sum())


def audit(refs, count):
    rows, backend = read_schedule(refs)
    if count % DIRECTIONS or not 8 <= count <= len(rows):
        raise ValueError("Inspect complete eight-heading stations")
    out = refs / "world" / f"preview-{count:04}" / "camera-audit"
    out.mkdir(exist_ok=True, parents=True)
    poses, centers, discrepancies, yaw_errors, comparisons = [], [], [], [], []
    width, height = 768, 432
    sift = cv2.SIFT_create(nfeatures=1800)
    matcher = cv2.BFMatcher()
    panels = []
    for base in range(0, count, DIRECTIONS):
        images, rotations, intrinsics = [], [], []
        for row in rows[base : base + DIRECTIONS]:
            meta = validate_reference(refs, row, backend)
            rgb = np.asarray(Image.open(refs / (row["id"] + ".png")).convert("RGB"))
            images.append(
                cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            )
            with np.load(refs / "world/rgbd" / (row["id"] + ".npz")) as f:
                if str(f["source"]) != meta["sha256"]:
                    raise ValueError(row["id"])
                R, t = f["W2C"][:, :3], f["W2C"][:, 3]
                c = -R.T @ t
                centers.append(c)
                discrepancies.append(float(np.linalg.norm(c[[0, 2]] - row["pose"][:2])))
                yaw = np.degrees(np.arctan2(R[2, 2], R[2, 0]))
                yaw_errors.append(float(abs((yaw - row["pose"][2] + 180) % 360 - 180)))
                poses.append(row["pose"])
                rotations.append(R)
                h, w = f["raw"].shape
                S = np.array(
                    [
                        [width / w, 0, (width / w - 1) / 2],
                        [0, height / h, (height / h - 1) / 2],
                        [0, 0, 1],
                    ]
                )
                intrinsics.append(S @ f["K"])
        for i in range(DIRECTIONS):
            j = (i + 1) % DIRECTIONS
            H = (
                intrinsics[j]
                @ rotations[j]
                @ rotations[i].T
                @ np.linalg.inv(intrinsics[i])
            )
            warped = cv2.warpPerspective(images[i], H, (width, height))
            valid = cv2.warpPerspective(
                np.full((height, width), 255, "u1"), H, (width, height)
            )
            valid = cv2.erode((valid == 255).astype("u1") * 255, np.ones((9, 9), "u1"))
            diff = abs(warped.astype("f4") - images[j])
            measured = compare(sift, matcher, warped, images[j], valid)
            entry = {
                "source": rows[base + i]["id"],
                "target": rows[base + j]["id"],
                "overlap": float((valid > 0).mean()),
                "overlap_rgb_mae_255": float(diff[valid > 0].mean()),
                "geometric_sift_matches": measured,
            }
            comparisons.append(entry)
            if i == 0 and base // 8 in (0, 5, 13):
                # Check the same matcher on a known shifted positive at the same overlap.
                control = cv2.convertScaleAbs(warped, alpha=0.94, beta=6)
                entry["photometric_positive_control"] = compare(
                    sift, matcher, warped, control, valid
                )
                y, x = np.where(valid > 0)
                box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
                panels.append((entry, warped[box], images[j][box]))
    centers = np.asarray(centers)
    center_set = np.unique(centers.round(6), axis=0)
    from scipy.spatial.distance import pdist

    old = json.loads((out.parent / "result.json").read_text())
    route = np.array([r["pose"][:2] for r in old["walk"]])
    stats = {
        "audited_views": count,
        "planned_stations": len({tuple(r["pose"][:2]) for r in rows}),
        "centers_from_extrinsics": len(center_set),
        "center_xz_max_error_m": max(discrepancies),
        "yaw_max_error_deg": max(yaw_errors),
        "maximum_baseline_m": float(pdist(center_set).max(initial=0)),
        "old_video_excursion_m": float(np.linalg.norm(route - route[0], axis=1).max()),
        "old_video_path_length_m": float(
            np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        ),
        "pairs": len(comparisons),
        "image_size": [width, height],
        "view_pairs_zero_matches": sum(
            r["geometric_sift_matches"] == 0 for r in comparisons
        ),
        "view_pairs_six_matches": sum(
            r["geometric_sift_matches"] >= 6 for r in comparisons
        ),
        "median_matches": float(
            np.median([r["geometric_sift_matches"] for r in comparisons])
        ),
        "median_overlap": float(np.median([r["overlap"] for r in comparisons])),
        "median_overlap_rgb_mae_255": float(
            np.median([r["overlap_rgb_mae_255"] for r in comparisons])
        ),
        "manifest_sha256": digest(refs.parent / "poses.json"),
        "comparisons": comparisons,
    }
    write_json(out / "report.json", stats)
    sheet = Image.new("RGB", (620, 38 + len(panels) * 250), "#172526")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (12, 10),
        "Same rays: earlier view reprojected (left) | next SDXL view (right)",
        fill="white",
    )
    for n, (entry, left, right) in enumerate(panels):
        y = 36 + 250 * n
        for j, img in enumerate((left, right)):
            im = Image.fromarray(img)
            im.thumbnail((290, 220))
            sheet.paste(im, (j * 310 + (310 - im.width) // 2, y))
        draw.text(
            (12, y + 224),
            entry["source"]
            + "  ->  "
            + entry["target"]
            + "  |  matches within 3 px: "
            + str(entry["geometric_sift_matches"]),
            fill="white",
        )
    sheet.save(out / "rotation-overlap.jpg", quality=94)
    print({k: v for k, v in stats.items() if k != "comparisons"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refs", type=Path, default=REFS)
    p.add_argument("--views", type=int, default=128)
    a = p.parse_args()
    cv2.setNumThreads(3)
    audit(a.refs, a.views)
