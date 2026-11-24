"""Small, differentiable multi-view Gaussian fit on CPU for the local Metal machine."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pose_validation.__main__ import write_report

from . import harbor_map_patrol as patrol
from . import lucid_world as lucid
from .gaussian_cpu import fragments, render
from .geometry import nearest_observations
from .town import load_world, save_world, sky_image
from .town_memory import SKY

SIZE = (144, 81)
MAX_FRAGMENTS = 16


def footprint(cloud, cam):
    px, ids, z, _ = fragments(cloud, cam)
    if not len(ids):
        return None
    order = np.lexsort((ids, z, px))
    px, ids = px[order], ids[order]
    starts = np.flatnonzero(np.r_[True, px[1:] != px[:-1]])
    slot = np.arange(len(px)) - np.repeat(starts, np.diff(np.r_[starts, len(px)]))
    keep = slot < MAX_FRAGMENTS
    members, local = np.unique(ids[keep], return_inverse=True)
    table = np.full((cam.height * cam.width, MAX_FRAGMENTS), len(members), np.int32)
    table[px[keep], slot[keep]] = local
    return torch.tensor(members), torch.from_numpy(table.astype("i8"))


def prepare(cloud, rows, root, map_first, read_frame=None):
    shots = []
    held = []
    for i, row in enumerate(rows):
        position = row["pose"]
        cam = patrol.camera(position).resized(*SIZE)
        if read_frame is None:
            folder = root / "frames" / row["id"]
            with np.load(folder / ("reference.npz" if map_first else "frame.npz")) as f:
                source_rgb = f["rgb"]
            with np.load(folder / ("depth.npz" if map_first else "frame.npz")) as f:
                sky = f["sky"]
        else:
            source_rgb, sky = read_frame(i)
        rgb = cv2.resize(source_rgb, SIZE, interpolation=cv2.INTER_AREA)
        valid = (
            cv2.resize((~sky).astype("f4"), SIZE, interpolation=cv2.INTER_AREA) > 0.95
        )
        # The held-out subset is excluded only from the Gaussian optimizer.
        hold = i % 7 == 3 or (1 < len(rows) < 4 and i == len(rows) - 1)
        dest = held if hold else shots
        dest.append((cam, rgb, valid, row["id"]))
        if i % 3 == 0:
            a = np.deg2rad(position[2])
            p = [
                position[0] - 0.14 * np.sin(a),
                position[1] + 0.14 * np.cos(a),
                position[2] + 8.0,
            ]
            extra = patrol.camera(p).resized(*SIZE)
            ids, _ = nearest_observations(cloud, extra, 0.90)
            mask = cv2.erode((ids >= 0).astype("u1"), np.ones((3, 3), "u1")).astype(
                bool
            )
            image = np.uint8(np.rint(cloud.rgb[np.maximum(ids, 0)] * 255))
            shots.append((extra, image, mask, "projection-" + row["id"]))
    return shots, held


def raster(cam, members, index, base, params):
    center, cov, color0, alpha0, radius = base
    delta, log_size, color, opacity = params
    xyz = center[members] + 0.35 * radius[members, None] * delta[members].tanh()
    R = torch.from_numpy(cam.world_to_camera[:, :3].astype("f4"))
    t = torch.from_numpy(cam.world_to_camera[:, 3].astype("f4"))
    xyz = xyz @ R.T + t
    z = xyz[:, 2].clamp_min(0.03)
    focal = float(cam.focal)
    uv = xyz[:, :2] / z[:, None] * focal + torch.from_numpy(
        cam.intrinsic[:2, 2].astype("f4")
    )
    jac = torch.zeros(len(members), 2, 3)
    jac[:, 0, 0] = focal / z
    jac[:, 1, 1] = focal / z
    slope = (xyz[:, :2] / z[:, None]).clamp(-1.4, 1.4)
    jac[:, :, 2] = -focal * slope / z[:, None]
    j = jac @ R
    v = (j @ cov[members] @ j.transpose(1, 2)) * torch.exp(
        0.6 * log_size[members].tanh()
    )[:, None, None]
    a, b, c = v[:, 0, 0] + 0.3, v[:, 0, 1], v[:, 1, 1] + 0.3
    d = (a * c - b * b).clamp_min(0.0001)
    conic = F.pad(torch.stack([c / d, -b / d, a / d], 1), (0, 0, 0, 1))
    uv = F.pad(uv, (0, 0, 0, 1))
    colors = F.pad(torch.sigmoid(color0[members] + color[members]), (0, 0, 0, 1))
    opacity = F.pad(torch.sigmoid(alpha0[members] + opacity[members]), (0, 1))
    order = torch.argsort(F.pad(z, (0, 1), value=1.0e9)[index], dim=1)
    f = index.gather(1, order)
    yy, xx = torch.meshgrid(
        torch.arange(cam.height), torch.arange(cam.width), indexing="ij"
    )
    pixel = torch.stack([xx, yy], -1).reshape(-1, 1, 2) + 0.5
    offset = pixel - uv[f]
    dx, dy = offset.unbind(-1)
    g = conic[f]
    exponent = (
        g[..., 0] * dx.square() + 2 * g[..., 1] * dx * dy + g[..., 2] * dy.square()
    ).clamp(0, 24)
    al = (opacity[f] * torch.exp(-0.5 * exponent)).clamp(max=0.999)
    al = torch.where(al >= 1 / 255, al, 0.0)
    trans = torch.cumprod(F.pad(1 - al, (1, 0), value=1.0), dim=1)
    rgb = ((trans[:, :-1] * al)[..., None] * colors[f]).sum(1)
    background = torch.from_numpy(
        sky_image(cam, SKY).astype("f4").reshape(-1, 3) / 255.0
    )
    return (rgb + trans[:, -1, None] * background).reshape(cam.height, cam.width, 3)


def loss_image(image, truth, mask):
    rgb = (image - truth).abs()[mask].mean()
    x = image.permute(2, 0, 1)[None]
    y = truth.permute(2, 0, 1)[None]
    # A masked 5x5 SSIM window excludes missing pixels from the local moments.
    w = mask.float()[None, None]
    avg = lambda t: F.avg_pool2d(t, 5, 1, 2)
    den = avg(w).clamp_min(0.0001)
    mean = lambda t: avg(t * w) / den
    mx, my = mean(x), mean(y)
    vx, vy = (mean(x * x) - mx * mx).clamp_min(0), (mean(y * y) - my * my).clamp_min(0)
    s = ((2 * mx * my + 0.0001) * (2 * (mean(x * y) - mx * my) + 0.0009)) / (
        (mx * mx + my * my + 0.0001) * (vx + vy + 0.0009)
    )
    return 0.8 * rgb + 0.2 * (1 - s[0, :, mask].mean())


def bake(root=None, *, map_first=False, rows=None, read_frame=None, fixed_xyz=False):
    root = root or lucid.OUT
    with TemporaryDirectory(dir=root, prefix="bake-cache-") as tmp:
        _bake(root, map_first, rows, read_frame, fixed_xyz, Path(tmp))


def _bake(root, map_first, rows, read_frame, fixed_xyz, tmp):
    torch.set_num_threads(4)
    torch.manual_seed(378)
    if rows is None:
        rows = patrol.read(
            root / ("references.json" if map_first else "generation.json")
        )["frames"]
        if len(rows) != len(patrol.read(lucid.OUT / "cameras.json")["poses"]):
            raise ValueError("Incomplete keyframe bank")
    cloud = load_world(root / "shared-initial.npz")[0]
    if not len(cloud):
        raise ValueError("No supported surface was registered from the keyframes")
    shots, held = prepare(cloud, rows, root, map_first, read_frame)
    cache = []
    for cam, rgb, mask, label in shots:
        footprint_data = footprint(cloud, cam)
        if footprint_data is None:
            continue
        members, idx = footprint_data
        mask = mask & (idx[:, 0].numpy().reshape(mask.shape) < len(members))
        if mask.sum() >= 64:
            entry = (
                cam,
                members,
                idx,
                torch.tensor(rgb / 255.0, dtype=torch.float32),
                torch.tensor(mask),
            )
            if len(rows) >= 128:
                path = tmp / f"{len(cache)}.pt"
                torch.save(entry[1:], path)
                cache.append((cam, path))
            else:
                cache.append(entry)
    if not cache:
        raise ValueError("No supported training rays")
    center, cov, rgb, opacity = map(
        torch.from_numpy, (cloud.means, cloud.covars, cloud.rgb, cloud.opacity)
    )
    radius = cov.diagonal(dim1=1, dim2=2).sum(1).sqrt().clamp(0.005, 0.75)
    base = (
        center,
        cov,
        torch.logit(rgb.clamp(0.002, 0.998)),
        torch.logit(opacity.clamp(0.002, 0.998)),
        radius,
    )
    params = [
        torch.nn.Parameter(torch.zeros_like(x)) for x in (center, radius, rgb, opacity)
    ]
    params[0].requires_grad_(not fixed_xyz)
    opt = torch.optim.Adam([p for p in params if p.requires_grad], lr=0.018)

    def materialize():
        delta, size, color, alpha = (v.detach() for v in params)
        return replace(
            cloud,
            means=(center + 0.35 * radius[:, None] * delta.tanh()).numpy(),
            covars=(cov * torch.exp(0.6 * size.tanh())[:, None, None]).numpy(),
            rgb=(base[2] + color).sigmoid().numpy(),
            opacity=(base[3] + alpha).sigmoid().numpy(),
        )

    def measure(c):
        # Common masks and denominators for every epoch; coverage is measured separately on 49 poses.
        total = 0.0
        pixels = 0
        for cam, rgb, mask, _ in held or shots[:1]:
            before = render(cloud, cam)
            test = render(c, cam)
            ok = mask & before.supported
            total += abs(test.rgb.astype(float) - rgb)[ok].sum() / 255
            pixels += ok.sum()
        if not pixels:
            raise ValueError("No supported pixels in the checkpoint selection views")
        return float(total / (3 * pixels))

    rng = np.random.default_rng(378943)
    best = measure(cloud)
    baseline = best
    save_world(root / "world.npz", cloud, SKY)
    history = []
    chosen = 0
    for epoch in range(1, 4):
        losses = []
        for j in rng.permutation(len(cache)):
            entry = cache[j]
            if len(entry) == 2:
                cam, path = entry
                members, idx, target, mask = torch.load(path, weights_only=True)
            else:
                cam, members, idx, target, mask = entry
            opt.zero_grad(set_to_none=True)
            pred = raster(cam, members, idx, base, params)
            loss = loss_image(pred, target, mask) + 0.001 * (
                params[0][members].tanh().square().mean()
                + params[1][members].tanh().square().mean()
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        current = materialize()
        value = measure(current)
        if value < best:
            save_world(root / "world.npz", current, SKY)
            best = value
            chosen = epoch
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "keyframe_holdout_mae": value,
            }
        )
        print("bake", history[-1], flush=True)
    write_report(
        root / "bake.json",
        {
            "keyframes": len(rows),
            "fixed_xyz": fixed_xyz,
            "real_keyframes_used": len(rows) - len(held),
            "reprojected_auxiliary": len(shots) - len(rows) + len(held),
            "usable_training_views": len(cache),
            "optimizer_holdout": [s[3] for s in held],
            "selection_views": "optimizer_holdout" if held else "single_training_view",
            "initial_heldout_mae": baseline,
            "selected_epoch": chosen,
            "best_heldout_mae": best,
            "epochs": history,
            "steps": 3 * len(cache),
            "gaussians": len(cloud),
            "resolution": SIZE,
            "max_fragments_per_pixel": MAX_FRAGMENTS,
        },
    )


if __name__ == "__main__":
    bake()
