"""Learn and evaluate multiview depth selection on masked SDXL completions of Hypersim scenes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from pose_validation.__main__ import write_report

from .bundle import digest
from .completion import save_rgb
from .gaussian_cpu import render
from .geometry import initialize
from .harbor_wall_stereo import projections
from .hypersim_visibility import camera, view, view_camera, visibility
from .keyframe_mask import optical_center
from .lora_reconstruction import read_rgb
from .town_memory import Projection, guide_image, holes

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "runs/experiment-04"
OUT = ROOT / "hypersim-fusion"
GATE = PROJECT / "docs/experiment-04/fusion-gate.json"
FRAMES = PROJECT / "data/hypersim-mask"
ADAPTER = ROOT / "t23d-harbor/training/adapter"
CONTROL = ROOT / "hypersim-visibility/control/control.pt"
PROMPT = (
    "A photograph of the same interior, continuous walls, floors and furnishings, natural indoor lighting."
)
NEGATIVE = "blur, lettering, collage, watermark"
SCALES = np.exp(np.linspace(np.log(0.65), np.log(1 / 0.65), 11)).astype(np.float32)


def rows(split=None):
    gate = json.loads(GATE.read_text())
    for group, scenes in gate["split"].items():
        if split is not None and group != split:
            continue
        for scene in scenes:
            for frame in gate["old_frame_ids"]:
                yield group, scene, frame, OUT / group / scene / f"{frame:04}"


def cameras(scene, frame):
    folder = FRAMES / scene
    with np.load(folder / f"{frame:04}.npz") as f:
        old, rgb, _ = view(f, 0, rgb_only=True)
    target = next(p for p in sorted(folder.glob("????.npz")) if int(p.stem) > frame)
    with np.load(target) as f:
        # All cached Hypersim images have the same native size as the source.
        native_width = round(2 * f["K"][0, 2] + 1)
        a, _ = view_camera(f, 0, native_width)
    c2w = np.linalg.inv(np.vstack([a.world_to_camera, [0, 0, 0, 1]]))
    cams = [a]
    for offset in (-0.20, 0.20):
        pose = c2w.copy()
        pose[:3, 3] += offset * c2w[:3, 0]
        cams.append(camera(a.intrinsic, pose))
    return old, rgb, target, cams


def old_depth(split, scene, frame, rgb=None):
    folder = {
        "train": "hypersim-disocclusion/train-inputs",
        "validation": "hypersim-keyframe-mask/prepared",
        "test": "hypersim-sam-boundary/depth",
    }[split]
    name = f"{scene}-{frame:04}.npz" if split == "test" else f"{scene}/depth-{frame:04}.npz"
    with np.load(ROOT / folder / name) as d:
        if rgb is not None and sha256(rgb.tobytes()).hexdigest() != d["rgb_sha256"].item():
            raise ValueError("Cached source depth was estimated from a different RGB")
        return d["depth"]


def prep():
    for split, scene, frame, folder in rows():
        old, rgb, target, cams = cameras(scene, frame)
        z = old_depth(split, scene, frame, rgb)
        cloud = initialize(old, rgb, z, 2, 1, max_depth_m=200)
        folder.mkdir(parents=True, exist_ok=True)
        for i, cam in enumerate(cams):
            obs = render(cloud, cam)
            edit = holes(obs)
            guide = guide_image(obs, edit)
            np.savez_compressed(
                folder / f"view-{i}.npz",
                rgb=obs.rgb,
                depth=obs.depth,
                alpha=obs.alpha,
                supported=obs.supported,
                edit=edit,
                guide=guide,
            )
        write_report(
            folder / "input.json",
            {
                "old": frame,
                "target": int(target.stem),
                "condition_sha256": [digest(folder / f"view-{i}.npz") for i in range(3)],
                "gate_sha256": digest(GATE),
            },
        )
        print("prepared", scene, frame, flush=True)


def read_condition(folder, i):
    with np.load(folder / f"view-{i}.npz") as f:
        return Projection(*(f[k] for k in ("rgb", "depth", "alpha", "supported"))), f["edit"], f["guide"]


def generate(args, records=None, *, view_count=3):
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline
    from PIL import Image

    from .inpaint import blend
    from .lora import ADAPTER_FILE, activate_adapter
    from .structural_control import attach, condition

    # "hard" is the original np.where paste (bit-identical); "poisson" is the inpainting study's
    # recommended seam blend (docs/inpainting).  Locked pixels are unchanged in both modes.
    mode = getattr(args, "blend", "hard")

    seed = json.loads(GATE.read_text())["seed"]
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(args.model),
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        add_watermarker=False,
    )
    activate_adapter(pipe, ADAPTER)
    pipe.to(args.device)
    pipe.enable_vae_tiling()
    for _, scene, frame, folder in (rows() if records is None else records):
        if (folder / "generation.json").exists():
            continue
        batch = [read_condition(folder, i) for i in range(view_count)]
        size = batch[0][0].rgb.shape[1::-1]
        handle = attach(
            pipe, CONTROL, np.stack([condition(obs) for obs, _, _ in batch]), size, device=args.device
        )
        try:
            with torch.inference_mode():
                result = pipe(
                    prompt=[PROMPT] * len(batch),
                    negative_prompt=[NEGATIVE] * len(batch),
                    image=[Image.fromarray(g) for _, _, g in batch],
                    mask_image=[Image.fromarray(e.astype(np.uint8) * 255) for _, e, _ in batch],
                    width=size[0],
                    height=size[1],
                    strength=0.72,
                    num_inference_steps=16,
                    guidance_scale=5.0,
                    generator=[torch.Generator(device="cpu").manual_seed(seed) for _ in batch],
                ).images
        finally:
            handle.remove()
        for i, ((obs, edit, _), im) in enumerate(zip(batch, result, strict=True)):
            rgb = np.asarray(im)
            if edit.any() and not rgb[edit].any():
                raise ValueError("Blank generated edit")
            save_rgb(folder / f"used-{i}.png", blend(rgb, obs.rgb, edit, mode))
        write_report(
            folder / "generation.json",
            ({"blend": mode} if mode != "hard" else {}) | {
                "seed": seed,
                "prompt": PROMPT,
                "adapter_sha256": digest(ADAPTER / ADAPTER_FILE),
                "control_sha256": digest(CONTROL),
                "input_sha256": digest(folder / "input.json"),
                "rgb_sha256": [digest(folder / f"used-{i}.png") for i in range(len(batch))],
            },
        )
        print("generated", scene, frame, flush=True)


def estimate(args, records=None):
    from depth_anything_3.api import DepthAnything3

    from .re10k import estimate_one

    model = DepthAnything3.from_pretrained(str(args.model), local_files_only=True).eval().to("cpu")
    for _, scene, frame, folder in (rows() if records is None else records):
        if (folder / "depth-2.npz").exists():
            continue
        if not (folder / "generation.json").exists():
            continue
        _, _, _, cams = cameras(scene, frame)
        provenance = json.loads((folder / "generation.json").read_text())
        for i, cam in enumerate(cams):
            obs, edit, _ = read_condition(folder, i)
            file = folder / f"used-{i}.png"
            rgb = read_rgb(file)
            if digest(file) != provenance["rgb_sha256"][i] or not np.array_equal(rgb[~edit], obs.rgb[~edit]):
                raise ValueError("Inpaint or locked RGB differs")
            raw, aux = estimate_one(model, rgb, cam, with_aux=True)
            ok = obs.supported & ~edit & np.isfinite(raw) & (raw > 0.1) & (obs.depth > 0.1)
            # Robust metric scale only, fitted on existing world rays.
            # A fully unobserved view has no metric anchor. Abstain for this view.
            scale = float(np.median(obs.depth[ok] / raw[ok])) if ok.any() else np.nan
            z = np.where((aux["sky"] < 0.5) & (raw > 0), scale * raw, np.nan).astype(np.float32)
            np.savez_compressed(folder / f"depth-{i}.npz", z=z, scale=scale, rgb_sha256=digest(file))
        print("depth", scene, frame, flush=True)


def features(split, scene, frame, folder):
    old, _, _, cams = cameras(scene, frame)
    source_z = old_depth(split, scene, frame)
    data = [read_condition(folder, i) for i in range(3)]
    colors = [read_rgb(folder / f"used-{i}.png").astype(np.float32) / 255 for i in range(3)]
    smooth = [cv2.blur(rgb, (3, 3)) for rgb in colors]
    depths = []
    for i in range(3):
        with np.load(folder / f"depth-{i}.npz") as f:
            if f["rgb_sha256"].item() != digest(folder / f"used-{i}.png"):
                raise ValueError("Stale DA3")
            depths.append(f["z"])
    a = cams[0]
    y, x = np.nonzero(data[0][1] & np.isfinite(depths[0]) & (depths[0] > 0.3))
    origins = optical_center(a)
    rays = a.rays()[y, x]
    prior = depths[0][y, x]
    dist = cv2.distanceTransform(data[0][1].astype(np.uint8), cv2.DIST_L2, 5)[y, x]
    features = []
    allowed = []
    for scale in SCALES:
        z = prior * scale
        points = origins + rays * z[:, None]
        _, px, zo, inside = projections(old, points)
        known = source_z[px[:, 1], px[:, 0]]
        safe = ~inside | ~np.isfinite(known) | (zo > known + np.maximum(0.05, 0.025 * known))
        elems = [
            np.log(z),
            np.full_like(z, np.log(scale)),
            np.minimum(dist / 24, 3),
            x / a.width,
            y / a.height,
        ]
        usable = []
        for b, rgb, s, zmap in zip(cams[1:], colors[1:], smooth[1:], depths[1:], strict=True):
            _, px, bz, inside = projections(b, points)
            u, v = px.T
            measured = zmap[v, u]
            ok = inside & np.isfinite(measured) & (measured > 0.3) & (bz > 0.3)
            rel = np.log(np.maximum(bz, 0.03) / np.maximum(measured, 0.03))
            dcol = abs(colors[0][y, x] - rgb[v, u]).mean(1)
            dpatch = abs(smooth[0][y, x] - s[v, u]).mean(1)
            # Reprojecting the independently predicted depth closes the cycle.
            pts = optical_center(b) + b.rays()[v, u] * np.where(ok, measured, 1)[:, None]
            uv, _, _, back = projections(a, pts)
            err = np.linalg.norm(uv - np.stack((x, y), 1), axis=1)
            ok &= back
            elems.extend(
                [
                    np.where(ok, np.clip(rel, -2, 2), 2),
                    np.where(ok, dcol, 1),
                    np.where(ok, dpatch, 1),
                    np.where(ok, np.minimum(err / 10, 2), 2),
                    ok.astype(float),
                ]
            )
            usable.append(ok)
        features.append(np.stack(elems, 1).astype(np.float16))
        allowed.append(safe & (z < 200) & (usable[0] | usable[1]))
    return np.stack(features, axis=1), np.stack(allowed, axis=1), y, x, prior


def labels(scene, frame, y, x):
    with np.load(FRAMES / scene / f"{frame:04}.npz") as f:
        src, _, old_z = view(f, 0)
    _, _, file, _ = cameras(scene, frame)
    with np.load(file) as f:
        target, _, truth = view(f, 0)
    valid, edit, hidden = visibility(src, old_z, target, truth)
    known = valid & ~edit
    return truth[y, x].astype(np.float32), known[y, x], hidden[y, x], int(known.sum()), int(hidden.sum())


def extract():
    for split, scene, frame, folder in rows():
        if (folder / "features.npz").exists() or not (folder / "depth-2.npz").exists():
            continue
        feats, allowed, y, x, z = features(split, scene, frame, folder)
        truth, seen, hidden, total_seen, total_hidden = labels(scene, frame, y, x)
        np.savez_compressed(
            folder / "features.npz",
            features=feats,
            allowed=allowed,
            prior=z,
            y=y,
            x=x,
            truth=truth,
            seen=seen,
            hidden=hidden,
            total_seen=total_seen,
            total_hidden=total_hidden,
        )
        print("features", scene, frame, flush=True)


def load_split(group):
    result = {}
    for _, scene, frame, folder in rows(group):
        with np.load(folder / "features.npz") as f:
            result[(scene, frame)] = {k: f[k] for k in f}
    return result


def network():
    from torch import nn

    return nn.Sequential(nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))


def fit(train, version):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(719)
    rng = np.random.default_rng(719)
    net = network()
    optim = torch.optim.AdamW(net.parameters(), lr=0.002)
    # Balance scene contributions; use a uniform ray sample per route, retaining every hypothesis on a ray.
    source = []
    for d in train.values():
        ids = np.flatnonzero((d["hidden"] | d["seen"]) & d["allowed"].any(1))
        if not len(ids):
            continue
        sample = rng.choice(ids, min(len(ids), 5000), replace=False)
        source.append(
            tuple(d[k][sample] for k in ("features", "allowed", "prior", "truth", "hidden", "seen"))
        )
    x, m, prior, gt, hid, seen = [torch.from_numpy(np.concatenate(a)) for a in zip(*source, strict=True)]
    x = x.float()
    z = prior[:, None] * torch.from_numpy(SCALES)
    error = (z / gt[:, None] - 1).abs()
    positive = hid[:, None] & (error <= 0.1)
    front = seen[:, None] & (
        z < gt[:, None] - torch.maximum(torch.full_like(gt[:, None], 0.05), 0.025 * gt[:, None])
    )
    losses = []
    for epoch in range(16):
        total = 0.0
        for ix in torch.randperm(len(x)).split(256):
            a = x[ix].clone()
            if version == 2:
                # Horizontal reflection interchanges the lateral support cameras.
                flip = torch.rand(len(ix)) < 0.5
                a[flip, :, 3] = 1 - a[flip, :, 3]
                a[flip, :, 5:10], a[flip, :, 10:15] = a[flip, :, 10:15].clone(), a[flip, :, 5:10].clone()
                for start in (5, 10):
                    # Perturb support-depth evidence while keeping the candidate and GT fixed.
                    jitter = 0.04 * torch.randn(len(ix), 1)
                    valid = a[:, :, start + 4] > 0
                    a[:, :, start] += jitter * valid
                    a[:, :, start + 3] = torch.where(
                        valid, (a[:, :, start + 3] * (1 + jitter)).clamp(0, 2), a[:, :, start + 3]
                    )
            score = net(a).squeeze(-1)
            logits = F.binary_cross_entropy_with_logits(score, positive[ix].float(), reduction="none")
            weight = 1 + 2 * positive[ix].float()
            if version == 2:
                weight = weight + 5 * front[ix].float()
            loss = (logits * weight)[m[ix]].mean()
            if version == 2:
                good = m[ix] & positive[ix]
                bad = m[ix] & ~positive[ix]
                eligible = good.any(1) & bad.any(1)
                if eligible.any():
                    best = score.masked_fill(~good, -100).max(1).values
                    wrong = score.masked_fill(~bad, -100).max(1).values
                    loss = loss + 0.15 * F.softplus(wrong[eligible] - best[eligible] + 0.5).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / len(x))
    return net.eval(), {"rays": len(x), "epochs": len(losses), "loss": losses, "version": version}


def proposals(d, mode, net=None):
    f = d["features"]
    if mode.startswith("fixed"):
        n = int(mode[-1]) - 1
        costs = []
        for start in (5, 10)[:n]:
            relative = np.abs(np.expm1(f[:, :, start].astype(np.float32)))
            ok = (
                (relative <= 0.03)
                & (f[:, :, start + 1] <= 20 / 255)
                & (f[:, :, start + 3] <= 0.10)
                & (f[:, :, start + 4] > 0.5)
            )
            cost = f[:, :, start + 2] + 0.035 * (abs(f[:, :, 1]) + abs(f[:, :, start]))
            costs.append(np.where(ok, -cost, -np.inf))
        scores = np.maximum.reduce(costs)
    else:
        import torch

        with torch.inference_mode():
            scores = np.concatenate(
                [
                    torch.sigmoid(net(torch.from_numpy(b).float()).squeeze(-1)).numpy()
                    for b in np.array_split(f, max(1, len(f) // 2048))
                ]
            )
    scores = np.where(d["allowed"], scores, -np.inf)
    idx = np.argmax(scores, axis=1)
    return d["prior"] * SCALES[idx], scores[np.arange(len(idx)), idx]


def summarize(data, preds, cutoff):
    result = {}
    for (scene, frame), d in data.items():
        z, s = preds[scene, frame]
        used = np.isfinite(s) & (s >= cutoff)
        true = d["truth"]
        selected = used & d["hidden"]
        good = selected & (abs(z / true - 1) <= 0.10)
        front = used & d["seen"] & (true - z > np.maximum(0.05, 0.025 * true))
        r = result.setdefault(
            scene,
            {
                "hidden": 0,
                "seen": 0,
                "accepted_hidden": 0,
                "correct": 0,
                "foreground": 0,
                "accepted": 0,
                "routes": 0,
            },
        )
        for key, val in (
            ("hidden", d["total_hidden"]),
            ("seen", d["total_seen"]),
            ("accepted_hidden", selected.sum()),
            ("correct", good.sum()),
            ("foreground", front.sum()),
            ("accepted", used.sum()),
            ("routes", 1),
        ):
            r[key] += int(val)
    for row in result.values():
        row["recall"] = row["correct"] / max(1, row["hidden"])
        row["precision"] = row["correct"] / max(1, row["accepted_hidden"])
    return result


def baselines(data):
    return {
        name: summarize(data, {k: proposals(v, name) for k, v in data.items()}, -np.inf)
        for name in ("fixed2", "fixed3")
    }


def decision(rows_, base):
    criteria = json.loads(GATE.read_text())["per_scene"]
    passed = {}
    margin = []
    for scene, r in rows_.items():
        b = base["fixed2"][scene]
        c = base["fixed3"][scene]
        diffs = [
            r["recall"] - b["recall"] - criteria["min_hidden_recall_gain_pp_over_two"] / 100,
            r["precision"] - criteria["min_hidden_precision"],
            (b["foreground"] + criteria["max_extra_false_foreground_pixels_over_two"] - r["foreground"])
            / max(1, b["seen"]),
            r["recall"] - c["recall"] - criteria["min_hidden_recall_gain_pp_over_fixed_three"] / 100,
        ]
        passed[scene] = bool(r["accepted_hidden"] and r["hidden"] and min(diffs) >= -1e-12)
        margin.extend(diffs)
    return passed, (
        sum(passed.values()),
        min(margin),
        sum(min(0, v) for v in margin),
        sum(r["recall"] for r in rows_.values()),
    )


def train_model():
    import torch

    torch.set_num_threads(3)
    train = load_split("train")
    val = load_split("validation")
    base = baselines(val)
    history = []
    chosen = None
    for version in (1, 2):
        net, log = fit(train, version)
        preds = {k: proposals(v, "learned", net) for k, v in val.items()}
        candidates = []
        # Select on validation only, favouring worst scene/criterion margin.
        for t in np.r_[0.025, np.arange(0.05, 0.951, 0.025)]:
            summary = summarize(val, preds, float(t))
            passed, utility = decision(summary, base)
            candidates.append((utility, float(t), summary, passed))
        utility, t, score, passed = max(candidates, key=lambda c: c[0])
        history.append({"training": log, "cutoff": t, "per_scene": score, "passed": passed})
        filename = OUT / f"model-v{version}.pt"
        torch.save(
            {
                "state": net.state_dict(),
                "cutoff": t,
                "version": version,
                "gate_sha256": digest(GATE),
                "scales": SCALES.tolist(),
            },
            filename,
        )
        if chosen is None or utility > chosen[0]:
            chosen = (utility, version, t, net, passed)
        write_report(
            OUT / "validation.json",
            {
                "gate_sha256": digest(GATE),
                "baselines": base,
                "models": history,
                "selected_version": chosen[1],
            },
        )
        print("validation", version, t, passed, flush=True)
        if all(passed.values()):
            break


def evaluate_test():
    import torch

    torch.set_num_threads(3)
    validation = json.loads((OUT / "validation.json").read_text())
    v = validation["selected_version"]
    state = torch.load(OUT / f"model-v{v}.pt", map_location="cpu", weights_only=True)
    if state["gate_sha256"] != digest(GATE) or state["gate_sha256"] != validation["gate_sha256"]:
        raise ValueError("Evaluation gate differs from training")
    vpass = next(m["passed"] for m in validation["models"] if m["training"]["version"] == v)
    t = state["cutoff"]
    model = network().eval()
    model.load_state_dict(state["state"])
    test = load_split("test")
    b = baselines(test)
    score = summarize(test, {k: proposals(d, "learned", model) for k, d in test.items()}, t)
    passed, _ = decision(score, b)
    write_report(
        OUT / "test.json",
        {
            "gate_sha256": digest(GATE),
            "model_sha256": digest(OUT / f"model-v{v}.pt"),
            "version": v,
            "cutoff": t,
            "baselines": b,
            "per_scene": score,
            "passed": passed,
            "deploy": all(vpass.values()) and all(passed.values()),
        },
    )
    print("test", passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "generate", "estimate", "features", "train", "test"])
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--blend", choices=["hard", "poisson"], default="hard",
                   help="How the generated edit is composited onto locked pixels (generate stage).")
    args = p.parse_args()
    if args.stage == "prepare":
        prep()
    elif args.stage == "generate":
        generate(args)
    elif args.stage == "estimate":
        estimate(args)
    elif args.stage == "features":
        extract()
    elif args.stage == "train":
        train_model()
    else:
        evaluate_test()
