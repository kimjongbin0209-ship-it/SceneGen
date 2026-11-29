"""Add numbered harbor stations by visibility of walkable map cells."""

import json
from pathlib import Path

import cv2
import numpy as np

from .town_geometry import camera_at

SIZE = (384, 216)
CELL = 0.5
RANGE = 12.0
TARGET = 0.90
STATION_BUDGET = 16
ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs/experiment-04/harbor-s00-s01-plan.json"
BASE = ROOT / "runs/experiment-04/harbor-lucid-map"
OUT = BASE / "station-first/warehouse-stereo"


def inside(xz, rect, margin=0):
    r = np.array(rect).reshape(2, 2)
    return ((xz >= r[0] - margin) & (xz <= r[1] + margin)).all(axis=-1)


def walkable(xz, m, clearance=0.0):
    land = np.logical_or.reduce([inside(xz, r) for r in m["land_m"] + m["sidewalks_m"]])
    occupied = np.logical_or.reduce(
        [inside(xz, b["footprint_m"], clearance) for b in m["buildings"]]
    )
    return land & ~occupied


def ground_cells(m):
    x0, z0, x1, z1 = m["ground_bounds_m"]
    z, x = np.mgrid[z0 + CELL / 2 : z1 : CELL, x0 + CELL / 2 : x1 : CELL]
    p = np.column_stack((x.ravel(), z.ravel()))
    return p[walkable(p, m)]


def sight(position, cells, m, maximum):
    delta = cells - position
    dist = np.linalg.norm(delta, axis=1)
    seen = (dist <= maximum) & (dist > 0)
    for b in m["buildings"]:
        rect = np.array(b["footprint_m"]).reshape(2, 2)
        # Parallel slab rays either miss that slab or never leave it.
        parallel = np.abs(delta) < 1.0e-10
        off = ((position < rect[0]) | (position > rect[1])) & parallel
        t = (rect[:, None, :] - position) / np.where(parallel, 1.0, delta)
        enter = np.maximum(0, np.where(parallel, -np.inf, t.min(0)).max(1))
        leave = np.minimum(1, np.where(parallel, np.inf, t.max(0)).min(1))
        seen &= ~(~off.any(1) & (leave > enter + 1.0e-8))
    return delta, seen


def view(delta, visible, yaw):
    cam = camera_at(0, 0, yaw, size=SIZE)
    direction, _ = cam.pose.basis
    z = delta @ direction
    side = delta @ cam.pose.basis[1]
    height = abs(cam.world_to_camera[1, 3])
    return (
        visible
        & (z > 0)
        & (abs(side) <= z * (cam.width / 2) / cam.focal)
        & (height * cam.focal <= z * (cam.height / 2))
    )


def counts(rows, cells, m, maximum):
    stations = {}
    for r in rows:
        p = np.array(r["pose"][:2])
        key = tuple(p)
        if key not in stations:
            stations[key] = np.zeros(len(cells), bool)
        stations[key] |= view(*sight(p, cells, m, maximum), r["pose"][2])
    return np.sum(list(stations.values()), axis=0)


def draw(cells, m, old, new, initial, final, path):
    x0, z0, x1, z1 = m["ground_bounds_m"]
    scale = 10

    def pixel(p):
        return (round((p[0] - x0) * scale), round((z1 - p[1]) * scale))

    panels = []
    for name, frequency, rows in [
        ("Existing cameras", initial, old),
        ("Expanded cameras", final, old + new),
    ]:
        canvas = np.full(
            (int((z1 - z0) * scale) + 1, int((x1 - x0) * scale) + 1, 3),
            (112, 79, 54),
            "u1",
        )
        for p, n in zip(cells, frequency, strict=True):
            x, y = pixel(p)
            cv2.rectangle(
                canvas,
                (x - 2, y - 2),
                (x + 2, y + 2),
                [(85, 104, 187), (166, 195, 140), (133, 174, 81)][min(int(n), 2)],
                -1,
            )
        for b in m["buildings"]:
            a, c = np.reshape(b["footprint_m"], (2, 2))
            cv2.rectangle(canvas, pixel(a), pixel(c), (70, 71, 77), -1)
        labels = set()
        for r in rows:
            x, z, yaw = r["pose"]
            px = pixel([x, z])
            rad = np.deg2rad(yaw)
            color = (5, 45, 229) if r in new else (63, 54, 46)
            cv2.line(
                canvas,
                px,
                pixel([x + 1.2 * np.cos(rad), z + 1.2 * np.sin(rad)]),
                color,
                1,
                cv2.LINE_AA,
            )
            if r["camera"] not in labels:
                cv2.circle(canvas, px, 3, color, -1)
                labels.add(r["camera"])
                if r in new:
                    cv2.putText(
                        canvas,
                        r["camera"][1:],
                        (px[0] + 3, px[1] - 4),
                        0,
                        0.35,
                        (0, 0, 0),
                        1,
                        cv2.LINE_AA,
                    )
        cv2.putText(
            canvas,
            name + " | %.1f%%" % (100 * (frequency > 0).mean()),
            (10, 23),
            0,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        panels.append(canvas)
    cv2.imwrite(str(path), np.hstack(panels))


def plan(pair):
    m = json.loads(PLAN.read_text())["map"]
    old = json.loads((BASE / "cameras.json").read_text())["poses"]
    cells = ground_cells(m)
    fixed = old + pair
    initial = counts(old, cells, m, RANGE)
    seen = counts(fixed, cells, m, RANGE)
    p0 = np.min(cells, axis=0)
    grid = cells[
        np.all(np.isclose((cells - p0) % 3.0, 0), axis=1) & walkable(cells, m, 0.35)
    ]
    existing = np.array([r["pose"][:2] for r in fixed])
    grid = grid[np.linalg.norm(grid[:, None] - existing, axis=2).min(1) >= 2.0]
    yaws = np.arange(0, 360, 30)
    visibility = []
    for p in grid:
        delta, valid = sight(p, cells, m, RANGE)
        visibility.append(np.stack([view(delta, valid, y) for y in yaws]))
    visibility = np.asarray(visibility)
    island = inside(cells, m["land_m"][-1])
    island_site = inside(grid, m["land_m"][-1])
    used = np.zeros(len(grid), bool)
    added = []
    for j in range(STATION_BUDGET):
        region_needs_island = (seen[island] > 0).mean() < TARGET or not any(
            inside(np.asarray(r["pose"][:2]), m["land_m"][-1]) for r in added
        )
        if (seen[~island] > 0).mean() >= TARGET and not region_needs_island:
            break
        # The first yaw maximizes new cells. Select the most complementary second yaw.
        need = seen == 0
        gains = np.count_nonzero(visibility & need, axis=2)
        a = gains.argmax(1)
        a_view = visibility[np.arange(len(grid)), a]
        extra = np.count_nonzero(visibility & (need & ~a_view)[:, None, :], axis=2)
        extra[np.arange(len(grid)), a] = -1
        b = extra.argmax(1)
        gain = gains[np.arange(len(grid)), a] + extra[np.arange(len(grid)), b]
        gain[used] = -1
        if (seen[~island] > 0).mean() >= TARGET and region_needs_island:
            gain[~island_site] = -1
        si = int(gain.argmax())
        if gain[si] <= 0:
            break
        used |= np.linalg.norm(grid - grid[si], axis=1) < 2.25
        n = 32 + j
        indices = [a[si]] + ([b[si]] if extra[si, b[si]] > 0 else [])
        for k, yi in enumerate(indices, 1):
            added.append(
                {
                    "id": f"C{n:02}-{k:02}",
                    "camera": f"C{n:02}",
                    "pose": [*grid[si].tolist(), float(yaws[yi])],
                    "view": "coverage",
                    "target": None,
                }
            )
        seen += np.logical_or.reduce(visibility[si, indices]).astype(int)
    island = inside(cells, m["land_m"][-1])

    def summary(v, subset):
        return {str(i): int((v[subset] >= i).sum()) for i in (1, 2)}

    scores = {}
    for maximum in (8.0, RANGE, 16.0):
        scores[str(maximum)] = {}
        for label, rows in [
            ("original", old),
            ("with_pair", fixed),
            ("expanded", fixed + added),
        ]:
            v = counts(rows, cells, m, maximum)
            scores[str(maximum)][label] = {
                k: summary(v, s)
                for k, s in [
                    ("all", np.ones(len(cells), bool)),
                    ("mainland", ~island),
                    ("island", island),
                ]
            }
    result = {
        "range_m": RANGE,
        "cell_m": CELL,
        "target": TARGET,
        "budget": STATION_BUDGET,
        "cells": len(cells),
        "island_cells": int(island.sum()),
        "scores": scores,
        "original": old,
        "pair": pair,
        "added": added,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    draw(cells, m, old, pair + added, initial, seen, OUT / "coverage.png")
    return result
