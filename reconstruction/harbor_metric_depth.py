"""Supervise DA2 corrections with metric Hypersim depth, per-image Pearson and optical zoom."""

import argparse
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import hypersim_fusion as bench
from .harbor_dense_capture import OUT, SIZE, write_json
from .lucid_da2 import MetricDepth

ROOT = OUT / "metric-depth"
ZOOMS = (1.0, 0.78, 1.28)
TRAIN_SEED = 1378
N_STEPS = 600
PATCH = (96, 54)
ARMS = ("metric", "pearson", "pearson_zoom")


def optical_view(frame, zoom, size=SIZE):
    # Base focal includes margin so even the widest crop exists in the native RGB-D.
    rgb = frame["rgb"]
    h, w = rgb.shape[:2]
    ow, oh = size
    k = frame["K"].copy()
    scale = max(ow / w, oh / h) * 1.32 * zoom
    k[:2, :2] *= scale
    k[:2, 2] = [(ow - 1) / 2, (oh - 1) / 2]
    y, x = np.mgrid[:oh, :ow]
    ray = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T
    pv = ray @ frame["K"].T
    xy = (pv[..., :2] / pv[..., 2:]).astype("f4")
    coords_ok = (
        (xy[..., 0] >= 0)
        & (xy[..., 0] < w - 1)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] < h - 1)
    )
    if not coords_ok.all():
        raise ValueError("Zoom extends beyond the native observation")
    color = cv2.remap(rgb, xy, None, cv2.INTER_LINEAR)
    z = cv2.remap(frame["depth"], xy, None, cv2.INTER_NEAREST)
    return color, z, k


def prepare(device):
    ROOT.mkdir(parents=True, exist_ok=True)
    split = json.loads(bench.GATE.read_text())["split"]
    if len({s for group in split.values() for s in group}) != sum(
        map(len, split.values())
    ):
        raise ValueError("Scene leakage")
    model = MetricDepth("Outdoor", device)
    write_json(
        ROOT / "protocol.json",
        {
            "split": split,
            "zooms": ZOOMS,
            "base_focal_multiplier": 1.32,
            "camera_size": SIZE,
            "seed": TRAIN_SEED,
            "steps": N_STEPS,
            "model": model.info,
            "loss": "smooth L1 metres (beta .25)/2 + .25 mean abs log depth + .35 (1-Pearson) per image",
            "selection": "Lowest scene-macro native validation AbsRel at fixed steps; test assessed after training.",
        },
    )
    for group, scenes in split.items():
        for scene in scenes:
            dest = ROOT / "observations" / group / scene
            dest.mkdir(parents=True, exist_ok=True)
            for fp in sorted((bench.FRAMES / scene).glob("????.npz")):
                with np.load(fp) as f:
                    for j, zoom in enumerate(ZOOMS):
                        path = dest / f"{fp.stem}-z{j}.npz"
                        if path.exists():
                            continue
                        rgb, z, k = optical_view(f, zoom)
                        raw, _ = model.estimate(rgb)
                        tmp = path.with_suffix(".tmp")
                        with tmp.open("wb") as fh:
                            np.savez_compressed(
                                fh,
                                rgb=rgb,
                                raw=raw.astype("f2"),
                                truth=z.astype("f4"),
                                K=k,
                                zoom=zoom,
                                frame=fp.stem,
                            )
                        tmp.replace(path)
            print(
                "DA2 observations",
                group,
                scene,
                len(list(dest.glob("*.npz"))),
                flush=True,
            )


def inputs(rgb, raw, k):
    h, w = raw.shape
    l = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4") / 255
    log = np.log(np.clip(raw, 0.05, 160)).astype("f4")
    y, x = np.mgrid[:h, :w]
    gx = (x - k[0, 2]) / k[0, 0]
    gy = (y - k[1, 2]) / k[1, 1]
    local = cv2.GaussianBlur(log, (0, 0), 3.5)
    fov = np.full_like(log, np.log(k[0, 0] / w))
    color = rgb.astype("f4") / 255
    # Low-resolution residual only. Preserve fine structure of frozen DA2 when applying it.
    features = np.stack(
        (
            log / 3,
            log - local,
            l - 0.5,
            color[..., 0] - color[..., 2],
            gx,
            gy,
            fov,
            np.abs(log - local),
        ),
        axis=-1,
    ).astype("f4")
    return torch.from_numpy(
        cv2.resize(features, PATCH, interpolation=cv2.INTER_AREA)
    ).permute(2, 0, 1)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feature):
        return 2 * torch.tanh(self.net(feature) / 2)


def pearson_loss(pred, target, valid):
    """Mean across usable images; constant or undersupported images carry no correlation loss."""
    axes = (-2, -1)
    valid = valid & torch.isfinite(pred) & torch.isfinite(target)
    n = valid.sum(axes, keepdim=True)
    # Invalid sensor depths may be NaN, even when masked. Zero them before any reductions.
    pred = torch.where(valid, pred, 0.0)
    target = torch.where(valid, target, 0.0)
    a = (pred - pred.sum(axes, keepdim=True) / n.clamp_min(1)) * valid
    b = (target - target.sum(axes, keepdim=True) / n.clamp_min(1)) * valid
    vara = a.square().sum(axes)
    varb = b.square().sum(axes)
    use = (n[..., 0, 0] >= 16) & (vara > 1.0e-5) & (varb > 1.0e-5)
    rho = (a * b).sum(axes) / (vara * varb).clamp_min(1.0e-10).sqrt()
    return ((1 - rho.clamp(-1, 1)) * use).sum() / use.sum().clamp_min(1)


def dense_prediction(model, rgb, raw, k):
    if model is None:
        return raw
    with torch.no_grad():
        corr = model(inputs(rgb, raw, k)[None])[0, 0].numpy()
    return raw * np.exp(
        cv2.resize(corr, raw.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    )


def training_cache(paths):
    arrays = []
    for f in paths:
        with np.load(f) as v:
            z = v["truth"]
            truth = cv2.resize(z, PATCH, interpolation=cv2.INTER_NEAREST)
            raw = v["raw"].astype("f4")
            image = inputs(v["rgb"], raw, v["K"])
            base = cv2.resize(raw, PATCH, interpolation=cv2.INTER_NEAREST)
            valid = np.isfinite(truth) & (truth > 0.2) & (truth < 80) & (base > 0.05)
            arrays.append(
                (
                    image,
                    torch.from_numpy(base)[None],
                    torch.from_numpy(np.where(valid, truth, 1.0))[None],
                    torch.from_numpy(valid)[None],
                )
            )
    return tuple(torch.stack(xx) for xx in zip(*arrays, strict=True))


def train_arm(arm, cache, base_ids):
    torch.manual_seed(TRAIN_SEED)
    model = Correction()
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    chooser = np.random.default_rng(TRAIN_SEED)
    zoom_rng = np.random.default_rng(TRAIN_SEED + 1)
    features, raw, target, valid = cache
    curve = []
    for step in range(N_STEPS):
        # Identical frames and update count for each arm; only the optical zoom may vary.
        idx = chooser.choice(base_ids, size=8, replace=True)
        if arm == "pearson_zoom":
            idx += zoom_rng.choice(3, size=len(idx), p=[0.5, 0.25, 0.25])
        pred = raw[idx] * model(features[idx]).exp()
        good = valid[idx]
        gt = target[idx]
        metric = F.smooth_l1_loss(pred[good], gt[good], beta=0.25) / 2
        log = (pred[good].log() - gt[good].log()).abs().mean()
        corr = pearson_loss(pred, gt, good)
        loss = metric + 0.25 * log + (0.35 * corr if arm != "metric" else 0)
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optim.step()
        if step % 100 == 0 or step == N_STEPS - 1:
            curve.append([step, float(metric.detach()), float(corr.detach())])
    torch.save(model.state_dict(), ROOT / (arm + ".pt"))
    return model.eval(), curve


def scores(pred, gt):
    ok = np.isfinite(gt) & (gt > 0.2) & (gt < 80) & np.isfinite(pred) & (pred > 0.0)
    a, b = pred[ok].astype("f8"), gt[ok].astype("f8")
    if not len(a):
        raise ValueError("No valid evaluation depth")
    delta = a - b
    return {
        "abs_rel": float(np.mean(abs(delta) / b)),
        "mae_m": float(np.mean(abs(delta))),
        "rmse_m": float(np.sqrt(np.mean(delta**2))),
        "bias_m": float(np.mean(delta)),
        "pearson": float(np.corrcoef(a, b)[0, 1]),
        "delta1": float(np.mean(np.maximum(a / b, b / a) < 1.25)),
    }


def evaluate(models, group):
    records = []
    for fp in sorted((ROOT / "observations" / group).glob("*/*.npz")):
        with np.load(fp) as v:
            for name, model in models.items():
                pred = dense_prediction(model, v["rgb"], v["raw"].astype("f4"), v["K"])
                records.append(
                    {
                        "scene": fp.parent.name,
                        "frame": int(v["frame"]),
                        "zoom": float(v["zoom"]),
                        "arm": name,
                        **scores(pred, v["truth"]),
                    }
                )
    grouped = {}
    for rec in records:
        key = (rec["arm"], str(rec["zoom"]), rec["scene"])
        grouped.setdefault(key, []).append(rec)
    tables = {}
    for (name, zoom, scene), values in grouped.items():
        data = tables.setdefault(name, {}).setdefault(zoom, {})
        data[scene] = {
            k: float(np.mean([v[k] for v in values]))
            for k in ("abs_rel", "mae_m", "rmse_m", "bias_m", "pearson", "delta1")
        }
    for by_zoom in tables.values():
        for data in by_zoom.values():
            data["macro"] = {
                k: float(np.mean([v[k] for v in data.values()]))
                for k in next(iter(data.values()))
            }
    write_json(ROOT / (group + "-frames.json"), records)
    return tables


def train():
    torch.set_num_threads(2)
    paths = sorted((ROOT / "observations/train").glob("*/*.npz"))
    base = np.arange(0, len(paths), 3)
    if not len(paths) or not all(
        [p.name[-6:] for p in paths[i : i + 3]] == ["z0.npz", "z1.npz", "z2.npz"]
        for i in base
    ):
        raise ValueError("Incomplete training zoom triples")
    cache = training_cache(paths)
    models = {"raw": None}
    curves = {}
    for name in ARMS:
        models[name], curves[name] = train_arm(name, cache, base)
    val = evaluate(models, "validation")
    best = min(val, key=lambda name: val[name]["1.0"]["macro"]["abs_rel"])
    write_json(
        ROOT / "selection.json",
        {"chosen": best, "curve": curves, "validation": val, "train_frames": len(base)},
    )
    test = evaluate(models, "test")
    write_json(ROOT / "test.json", test)
    print(
        "validation chosen",
        best,
        "native held-out",
        {k: v["1.0"]["macro"] for k, v in test.items()},
        flush=True,
    )


def apply_views(limit):
    from .bundle import digest
    from .gaussian_cpu import render
    from .harbor_dense_capture import PARENT, calibrated_depth
    from .town import load_world
    from .town_geometry import camera_at

    torch.set_num_threads(2)
    models = {}
    hashes = {}
    for name in ARMS:
        model = Correction()
        path = ROOT / (name + ".pt")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[name] = model.eval()
        hashes[name] = digest(path)
    dest = ROOT / "harbor"
    dest.mkdir(exist_ok=True)
    world = load_world(PARENT)[0]
    rows = json.loads((OUT / "cameras.json").read_text())["rows"][:limit]
    for row in rows:
        path = OUT / "frames" / (row["id"] + ".npz")
        target = dest / path.name
        if not path.exists():
            break
        sig = digest(path) + "|" + ",".join(hashes.values())
        if target.exists():
            with np.load(target) as f:
                if f["signature"].item() == sig:
                    continue
        with np.load(path) as f:
            rgb, raw, k = f["rgb"], f["raw"].astype("f4"), f["K"]
        cam = camera_at(*row["pose"], size=SIZE)
        obs = render(world, cam)
        arrays = {}
        for name, model in models.items():
            pred = dense_prediction(model, rgb, raw, k)
            scale, _, _ = calibrated_depth(cam, rgb, pred, obs)
            arrays[name] = pred.astype("f2")
            arrays[name + "_scale"] = scale
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, signature=sig, **arrays)
        tmp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train", "run", "apply"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=1024)
    a = p.parse_args()
    if a.stage in ("prepare", "run"):
        prepare(a.device)
    if a.stage in ("train", "run"):
        train()
    if a.stage == "apply":
        apply_views(a.limit)
