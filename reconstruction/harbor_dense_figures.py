"""Render the measured ground visibility and representative held-out metric-depth maps."""

import json

import cv2
import numpy as np
import torch

from . import harbor_camera_coverage as coverage
from .harbor_dense_capture import OUT
from .harbor_dense_fusion import Bank
from .harbor_metric_depth import ARMS, ROOT, Correction, dense_prediction


def label(canvas, text, position, size=0.52):
    cv2.putText(
        canvas,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        (39, 56, 43),
        1,
        cv2.LINE_AA,
    )


def ground_map():
    layout = json.loads(coverage.PLAN.read_text())["map"]
    lo_x, lo_z, hi_x, hi_z = layout["ground_bounds_m"]
    scale = 6
    width, height = int((hi_x - lo_x) * scale), int((hi_z - lo_z) * scale)
    palette = np.array(
        [(186, 193, 198), (157, 195, 218), (127, 171, 87), (87, 102, 28)], "u1"
    )

    def point(x, z):
        return round((x - lo_x) * scale), round((hi_z - z) * scale)

    strips = []
    for n, paired in ((80, True), (1024, False)):
        bank = Bank(n, paired=paired)
        cells, counts = bank.coverage_cells()
        row = []
        for key, title in (
            ("geometric", "Map line of sight"),
            ("raw_depth", "DA2 floor-depth agreement"),
        ):
            v = counts[key]
            img = np.full((height + 30, width, 3), (211, 199, 143), "u1")
            for (x, z), num in zip(cells, v, strict=True):
                p = point(x - 0.25, z + 0.25)
                # Half-metre cells, with integer-aligned edges on this map.
                cv2.rectangle(
                    img,
                    p,
                    (p[0] + 2, p[1] + 2),
                    tuple(map(int, palette[min(3, num)])),
                    -1,
                )
            for b in layout["buildings"]:
                x0, z0, x1, z1 = b["footprint_m"]
                cv2.rectangle(img, point(x0, z1), point(x1, z0), (97, 101, 107), -1)
            for x, z in bank.centers:
                cv2.circle(img, point(x, z), 1, (30, 34, 33), -1)
            img[height:] = (245, 246, 240)
            label(
                img,
                f"{n} views | {title} | >=2: {(v >= 2).mean() * 100:.1f}%",
                (6, height + 20),
                0.42,
            )
            row.append(img)
        strips.append(np.hstack(row))
    legend = np.full((36, 2 * width, 3), (245, 246, 240), "u1")
    label(legend, "Observing stations", (7, 24))
    for j, name in enumerate(["0", "1", "2", "3+"]):
        x = 180 + 65 * j
        cv2.rectangle(legend, (x, 10), (x + 18, 25), tuple(map(int, palette[j])), -1)
        label(legend, name, (x + 24, 24))
    label(legend, "Black dots mark camera positions", (453, 24), 0.46)
    cv2.imwrite(str(OUT / "ground-comparison.png"), np.vstack([*strips, legend]))


def test_depth():
    models = {}
    for arm in ARMS:
        net = Correction()
        net.load_state_dict(
            torch.load(ROOT / (arm + ".pt"), map_location="cpu", weights_only=True)
        )
        models[arm] = net.eval()
    columns = (
        "RGB",
        "GT (metres)",
        "Raw DA2",
        "Metric",
        "Metric + Pearson",
        "Pearson + zoom",
    )
    h, w, margin, head = 95, 168, 135, 33
    images = []
    header = np.full((head, margin + w * len(columns), 3), 244, "u1")
    for j, name in enumerate(columns):
        label(header, name, (margin + j * w + 4, 22), 0.53)
    images.append(header)
    for scene in sorted((ROOT / "observations/test").iterdir()):
        ids = sorted(scene.glob("*-z0.npz"))
        frame = ids[len(ids) // 2].stem.split("-")[0]
        for suffix in ("z1", "z0", "z2"):
            with np.load(scene / f"{frame}-{suffix}.npz") as f:
                rgb, k, raw, truth = f["rgb"], f["K"], f["raw"].astype("f4"), f["truth"]
                row = np.full((h, header.shape[1], 3), 244, "u1")
                label(row, scene.name, (5, 27), 0.49)
                label(row, f"Frame {frame}", (5, 47), 0.45)
                label(row, f"Zoom {float(f['zoom']):.2f}x", (5, 67), 0.45)
                row[:, margin : margin + w] = cv2.resize(
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (w, h)
                )
                depths = [truth, raw] + [
                    dense_prediction(net, rgb, raw, k) for net in models.values()
                ]
                for j, depth in enumerate(depths, 1):
                    valid = np.isfinite(depth) & (depth > 0)
                    b = np.uint8(np.clip(np.where(valid, depth, 0) / 12, 0, 1) * 255)
                    color = cv2.applyColorMap(255 - b, cv2.COLORMAP_VIRIDIS)
                    color[~valid] = 0
                    row[:, margin + j * w : margin + (j + 1) * w] = cv2.resize(
                        color, (w, h), interpolation=cv2.INTER_AREA
                    )
                images.append(row)
    footer = np.full_like(header, 244)
    gradient = cv2.applyColorMap(
        np.linspace(255, 0, 176).astype("u1")[None, :], cv2.COLORMAP_VIRIDIS
    )
    footer[9:22, 62:238] = gradient
    label(footer, "0 m", (14, 22))
    label(footer, "12+ m", (246, 22))
    label(
        footer,
        "Fixed colour scale across all scenes and optical zooms. Invalid depth is black.",
        (365, 22),
        0.48,
    )
    cv2.imwrite(str(OUT / "metric-depth-comparison.png"), np.vstack([*images, footer]))


if __name__ == "__main__":
    ground_map()
    test_depth()
