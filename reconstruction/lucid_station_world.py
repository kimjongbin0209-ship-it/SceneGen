"""Register all directions at each camera center, then expand a shared world across stations."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_da2 as da2
from . import lucid_map_first as refs
from . import lucid_world as lucid
from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize, interior
from .keyframe_mask import optical_center
from .town import load_world, save_world
from .town_memory import SKY

OUT = lucid.OUT / "station-first"


def pan_depth(cam, priors):
    """Pull an optical-axis depth along the same world ray. A rotation changes camera Z."""
    shape = (cam.height, cam.width)
    best = np.zeros(shape, "f4")
    target = np.full(shape, np.nan, "f4")
    colors = np.zeros((*shape, 3), "u1")
    for old, rgb, z in priors:
        if not np.allclose(optical_center(cam), optical_center(old)):
            raise ValueError("Pan depth needs identical optical centers")
        ray = cam.rays() @ old.world_to_camera[:, :3].T
        q = ray[..., 2]
        pix = ray @ old.intrinsic.T
        uv = (pix[..., :2] / np.maximum(q[..., None], 1e-6)).astype("f4")
        x, y = uv.transpose(2, 0, 1)
        measured = cv2.remap(
            z,
            x,
            y,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=np.nan,
        )
        margin = np.minimum.reduce([x, y, old.width - 1 - x, old.height - 1 - y])
        accept = (q > 0.05) & np.isfinite(measured) & (margin > best)
        target[accept] = measured[accept] / q[accept]
        warped = cv2.remap(rgb, x, y, cv2.INTER_LINEAR)
        colors[accept] = warped[accept]
        best[accept] = margin[accept]
    return target, colors


def fit_depth(raw, target, consistent):
    """Scale/offset calibration with fixed, disjoint fit, selection and audit image tiles."""
    yy, xx = np.indices(raw.shape)
    tiles = ((xx // 12) + 2 * (yy // 12)) % 5
    ok = consistent & interior(raw) & interior(target) & (raw > 0.1) & (target > 0.1)
    train = ok & (tiles >= 2) & (xx % 2 == 0) & (yy % 2 == 0)
    select = ok & (tiles == 1)
    test = ok & (tiles == 0)
    coeff = np.array([1.0, 0.0])
    info = {
        "train": int(train.sum()),
        "selection": int(select.sum()),
        "audit": int(test.sum()),
        "method": "input_gauge",
    }
    if train.sum() >= 96 and select.sum() >= 48:
        x, y = raw[train].astype(float), target[train].astype(float)
        s = float(np.clip(np.median(y / x), 0.05, 20))
        variants = {"input_gauge": coeff, "scale": np.array([s, 0.0])}
        if np.ptp(np.percentile(x, [10, 90])) > 0.15 * np.median(x):
            bmax = 0.35 * np.median(y)
            sol = least_squares(
                lambda ab: (ab[0] * x + ab[1] - y) / y,
                [s, 0.0],
                bounds=([0.05, -bmax], [20, bmax]),
                loss="soft_l1",
                f_scale=0.035,
            )
            if (sol.x[0] * np.nanpercentile(raw, 1) + sol.x[1]) > 0.15:
                variants["scale_shift"] = sol.x

        def error(ab, mask):
            return float(
                np.median(np.abs((ab[0] * raw[mask] + ab[1]) / target[mask] - 1))
            )

        choice = min(variants, key=lambda k: error(variants[k], select))
        coeff = variants[choice]
        info["method"] = choice
        if test.any():
            info["audit_absrel"] = {k: error(ab, test) for k, ab in variants.items()}
            info["selected_audit"] = info["audit_absrel"][choice]
    z = (coeff[0] * raw + coeff[1]).astype("f4")
    z[(z <= 0.15) | (z >= 160)] = np.nan
    return z, {**info, "scale": float(coeff[0]), "shift_m": float(coeff[1])}


def surface(cam, rgb, z, mask, source):
    # Keep discontinuity pixels as small splats. Neighbor validity affects their normal only.
    take = mask & np.isfinite(z) & (z > 0.3) & (z < 160)
    if not take[1::2, 1::2].any():
        return lucid.empty()
    return initialize(cam, rgb, np.where(take, z, np.nan), 2, source, max_depth_m=160)


def groups(rows):
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        grouped[r["camera"]].append((i, r))
    return grouped


def build_locals(root=da2.ROOT, out=OUT):
    rows = patrol.read(root / "references.json")["frames"]
    result = {}
    for station, group in groups(rows).items():
        local = lucid.empty()
        previous = []
        result[station] = []
        for i, row in group:
            folder = root / "frames" / row["id"]
            if digest(folder / "reference.npz") != row["reference_sha256"]:
                raise ValueError("Reference changed")
            with (
                np.load(folder / "reference.npz") as ref,
                np.load(folder / "depth.npz") as dep,
                np.load(folder / "registration.npz") as reg,
            ):
                if dep["input"].item() != row["reference_sha256"]:
                    raise ValueError("Depth / camera mismatch")
                rgb = ref["rgb"]
                raw = np.where(
                    ~dep["sky"] & (dep["raw"] > 0.1), dep["raw"] * reg["scale"], np.nan
                ).astype("f4")
                cam = patrol.camera(row["pose"])
                if not (
                    np.allclose(cam.intrinsic, ref["K"])
                    and np.allclose(cam.world_to_camera, ref["world_to_camera"])
                ):
                    raise ValueError("Saved camera calibration differs")
            prior, oldrgb = pan_depth(cam, previous)
            match = abs(rgb.astype(float) - oldrgb).mean(2) < 20
            z, meta = fit_depth(raw, prior, match)
            # Earlier trusted rays own their geometry. This prevents doubled sheets even
            # when both decoders place shared pixels at different depths.
            layer = surface(cam, rgb, z, ~np.isfinite(prior), i)
            local = local.append(layer)
            merged = np.where(np.isfinite(prior), prior, z)
            previous.append((cam, rgb, merged))
            dest = out / "local" / station / row["id"]
            dest.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(
                dest / "view.npz",
                z=z,
                merged=merged,
                K=cam.intrinsic,
                world_to_camera=cam.world_to_camera,
                means=layer.means,
                source=row["id"],
            )
            result[station].append(
                {
                    "id": row["id"],
                    "r": row["pose"],
                    "ref": row["reference_sha256"],
                    "same_ray": int(np.isfinite(prior).sum()),
                    "new_gaussians": len(layer),
                    **meta,
                }
            )
        save_world(out / "local" / station / "world.npz", local, SKY)
    write_report(
        out / "stations.json",
        {"input": digest(root / "references.json"), "stations": result},
    )
    print("Local worlds", len(result), sum(map(len, result.values())), flush=True)


def walk_order(grouped, first):
    remaining = dict(grouped)
    while remaining:
        g = remaining.pop(first)
        yield first, g
        if remaining:
            xz = g[0][1]["pose"][:2]
            first = min(
                remaining,
                key=lambda s: (
                    np.linalg.norm(np.subtract(remaining[s][0][1]["pose"][:2], xz)),
                    s,
                ),
            )


def verify_walk_inputs(root, out, first):
    from .harbor_learned_preview import PUBLIC

    lucid.record_checkpoints(out)
    model = patrol.read(root / "model.json")
    weights = PUBLIC / "DA2-Metric-Outdoor-Large/model.safetensors"
    if model["weights_sha256"] != digest(weights):
        raise ValueError("DA2 weights differ from those used for station RGB-D")
    manifest = {
        "seed_station": first,
        "stations": digest(out / "stations.json"),
        "map": digest(lucid.design.PLAN),
        "camera_schedule": digest(lucid.OUT / "cameras.json"),
        "overview": digest(lucid.OUT / "overview.png"),
        "sdxl_da3_control": digest(out / "checkpoints.json"),
        "da2_weights": model["weights_sha256"],
    }
    dst = out / "walk-inputs.json"
    if dst.exists() and patrol.read(dst) != manifest:
        raise ValueError(
            "Model, map or station bank changed; choose a fresh walk directory"
        )
    write_report(dst, manifest)


def walk(root=da2.ROOT, out=OUT, first=None):
    from .re10k import estimate_one

    (out / "walk-checkpoints").mkdir(parents=True, exist_ok=True)
    rows = patrol.read(root / "references.json")["frames"]
    grouped = groups(rows)
    first = first or ("C08" if "C08" in grouped else rows[0]["camera"])
    if first not in grouped:
        raise ValueError(f"Unknown starting station {first}")
    verify_walk_inputs(root, out, first)
    banks = patrol.read(out / "stations.json")
    if banks["input"] != digest(root / "references.json"):
        raise ValueError("Unregistered references")
    geom, conditions, prompts = refs.inputs()
    if [r["id"] for r in geom] != [r["id"] for r in rows]:
        raise ValueError("Map pose schedule differs")
    history = []
    records = []
    painter = metric = None
    signature = digest(out / "stations.json")
    for station, group in walk_order(grouped, first):
        local_path = out / "local" / station / "world.npz"
        local = load_world(local_path)[0]
        local_hash = digest(local_path)
        if station == first:
            world = local
        for i, row in group:
            name = row["id"]
            folder = out / "frames" / name
            folder.mkdir(parents=True, exist_ok=True)
            cam = patrol.camera(row["pose"])
            projected = render(world, cam)
            local_view = render(local, cam)
            obs = projected
            known = obs.supported
            folder0 = root / "frames" / name
            with np.load(folder0 / "reference.npz") as f:
                reference = f["rgb"]
            before = len(world)
            if station == first:
                rgb = reference
                z = obs.depth
                added = 0
                info = {"method": "registered_station"}
                sky = ~known
            else:
                mapguide, regions, words, _ = conditions[i]
                # Existing local pictures condition only the still-open part of the rendered image.
                appearance = np.where(
                    local_view.supported[..., None], local_view.rgb, reference
                )
                hint = cv2.addWeighted(appearance, 0.78, mapguide, 0.22, 0)
                guide = lucid.street_guide(obs, known, hint)
                guide[known] = obs.rgb[known]
                inp = folder / "generated.npz"
                seed = row["seed"]
                if inp.exists():
                    with np.load(inp) as f:
                        if (
                            f["signature"].item() != signature
                            or f["local"].item() != local_hash
                            or f["seed"].item() != seed
                            or not np.array_equal(f["guide"], guide)
                            or not np.array_equal(f["known"], known)
                        ):
                            raise ValueError("Walk inputs changed at " + name)
                        rgb, raw, sky = f["rgb"], f["raw"], f["sky"]
                else:
                    if painter is None:
                        painter = patrol.Painter(prompts)
                        metric = da2.MetricDepth("Outdoor", "mps")
                    if known.all():
                        rgb = obs.rgb.copy()
                    else:
                        rgb, _ = painter.image(
                            cam,
                            obs,
                            ~known,
                            guide,
                            {"prompts": prompts},
                            seed,
                            np.zeros((*known.shape, 4), "u1"),
                            prompt_key=name,
                            regions=regions,
                            words=words,
                            map_initialization=True,
                            use_reference=bool(known.any()),
                        )
                    if not np.array_equal(rgb[known], obs.rgb[known]):
                        raise ValueError("Observed RGB changed")
                    raw, _ = metric.estimate(rgb)
                    _, aux = estimate_one(painter.depth, rgb, cam, with_aux=True)
                    sky = aux["sky"] > 0.5
                    tmp = inp.with_name("partial.npz")
                    np.savez_compressed(
                        tmp,
                        rgb=rgb,
                        raw=raw,
                        sky=sky,
                        known=known,
                        guide=guide,
                        signature=signature,
                        local=local_hash,
                        seed=seed,
                    )
                    tmp.replace(inp)
                raw = np.where(sky, np.nan, raw)
                scale, _ = patrol.outline.ground_scale(cam, raw)
                z, info = fit_depth(
                    raw * scale, np.where(known, obs.depth, np.nan), known
                )
                layer = surface(cam, rgb, z, ~known, i)
                safe = lucid.protect(layer, history)
                world = world.append(safe)
                added = len(safe)
                info.update(candidates=len(layer), ground_scale=float(scale))
            after = render(world, cam)
            history.append((cam, np.where(after.supported, after.depth, np.nan)))
            for key, img in [
                ("before", obs.rgb),
                ("rgb", rgb),
                ("after", after.rgb),
                ("depth", lucid.preview_depth(z)),
                ("edit", np.uint8(~known) * 255),
            ]:
                save_rgb(folder / (key + ".png"), img)
            note = {
                "id": name,
                "station": station,
                "before": before,
                "after": len(world),
                "added": added,
                "known": int(known.sum()),
                "newly_supported": int((~known & after.supported).sum()),
                "lost": int((known & ~after.supported).sum()),
                "front_shift": int(
                    (
                        known
                        & after.supported
                        & (after.depth < obs.depth - np.maximum(0.12, 0.10 * obs.depth))
                    ).sum()
                ),
                **info,
            }
            records.append(note)
            print(
                len(records),
                "/",
                len(rows),
                name,
                note["newly_supported"],
                added,
                flush=True,
            )
        save_world(out / "walk-checkpoints" / (station + ".npz"), world, SKY)
        write_report(
            out / "walk.json",
            {"seed_station": first, "station_manifest": signature, "frames": records},
        )
    save_world(out / "world.npz", world, SKY)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("local", "walk"))
    p.add_argument("--root", type=Path, default=da2.ROOT)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--first", help="starting station (harbor default C08)")
    args = p.parse_args()
    if args.stage == "local":
        build_locals(args.root, args.output)
    else:
        walk(args.root, args.output, args.first)
