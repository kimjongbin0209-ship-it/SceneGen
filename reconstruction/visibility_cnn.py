"""Train and audit a compact render-to-edit-mask CNN on scene-disjoint view pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pose_validation.__main__ import write_report
from .bundle import digest
from .town_memory import Projection, holes


SEED = 378502


def projection(d):
    return Projection(
        d["rgb"], d["render_z"].astype(np.float32), d["alpha"].astype(np.float32), d["supported"]
    )


def features(p):
    z = np.where(p.supported, np.log1p(np.clip(p.depth, 0, 200)) / np.log(201.0), 0).astype(np.float32)
    gray = cv2.cvtColor(p.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    edge = np.maximum(abs(cv2.Sobel(gray, -1, 1, 0)), abs(cv2.Sobel(gray, -1, 0, 1))).clip(0, 1)
    return np.stack((p.alpha, p.supported, z, gray, edge)).astype(np.float32)


class VisibilityCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(5, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )
        self.context = nn.Sequential(
            nn.AvgPool2d(2, ceil_mode=True),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=3, dilation=3),
            nn.ReLU(),
            nn.Conv2d(24, 16, 3, padding=6, dilation=6),
            nn.ReLU(),
        )
        self.output = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        local = self.local(x)
        coarse = F.interpolate(self.context(local), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(torch.cat((local, coarse), dim=1))[:, 0]


def load_model(path, device="cuda"):
    archive = torch.load(path, map_location="cpu", weights_only=True)
    net = VisibilityCNN().to(device).eval()
    net.load_state_dict(archive["weights"])
    return net, archive["threshold"]


@torch.inference_mode()
def predict(p, model):
    net, threshold = model
    f = torch.from_numpy(features(p)).to(next(net.parameters()).device)
    return (net(f[None])[0].sigmoid() >= threshold).cpu().numpy()


def counts(pred, edit, valid, hidden):
    return np.array(
        [
            (pred & edit & valid).sum(),
            (pred & ~edit & valid).sum(),
            (~pred & edit & valid).sum(),
            (~pred & ~edit & valid).sum(),
            (pred & hidden).sum(),
            hidden.sum(),
        ],
        np.int64,
    )


def metrics(v):
    tp, fp, fn, tn, hit, total = map(int, v)
    return dict(
        iou=tp / max(tp + fp + fn, 1),
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        seen_edited=fp / max(fp + tn, 1),
        hidden_recall=hit / total if total else None,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        hidden=total,
        hidden_hit=hit,
    )


def cache(root, rows):
    data = []
    for row in rows:
        with np.load(root / (row["id"] + ".npz")) as d:
            p = projection(d)
            data.append((row, features(p).astype(np.float16), d["edit"], d["valid"], d["hidden"], holes(p)))
    return data


@torch.inference_mode()
def evaluate(net, data, device, thresholds):
    grouped = defaultdict(lambda: np.zeros(6, np.int64))
    for row, x, edit, valid, hidden, base in data:
        prob = net(torch.as_tensor(x, device=device, dtype=torch.float32)[None])[0].sigmoid().cpu().numpy()
        for name, m in [("geometry", base), *((str(t), prob >= t) for t in thresholds)]:
            grouped[(row["route"], name)] += counts(m, edit, valid, hidden)
    return {
        kind: {arm: metrics(v) for (route, arm), v in grouped.items() if route == kind}
        for kind in sorted({row[0] for row in grouped})
    }


def train(root, out, steps):
    from .cuda import MemoryBudget
    from .completion import BUDGET

    rows = json.loads((root / "pairs.json").read_text())["rows"]
    groups = {k: [r for r in rows if r["id"].split("/")[0] == k] for k in ("train", "val", "test")}
    scenes = {k: {r["scene"] for r in v} for k, v in groups.items()}
    if len(set.union(*scenes.values())) != sum(map(len, scenes.values())) or any(
        {r["route"] for r in v} != {"yaw", "translation"} for v in groups.values()
    ):
        raise ValueError("Require scene-disjoint splits containing both routes.")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda"
    training = cache(root, groups["train"])
    val = cache(root, groups["val"])
    net = VisibilityCNN().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    best = -1.0
    scores = []
    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
    with MemoryBudget(BUDGET) as mem, mem.measure("visibility_cnn"):
        for step in range(1, steps + 1):
            batch = []
            for i in rng.integers(len(training), size=8):
                _, x, e, v, _, _ = training[i]
                h, w = e.shape
                r, c = rng.integers(h - 128 + 1), rng.integers(w - 128 + 1)
                crop = np.s_[r : r + 128, c : c + 128]
                batch.append((x[:, crop[0], crop[1]], e[crop], v[crop]))
            x, y, v = [torch.as_tensor(np.stack(z), device=device, dtype=torch.float32) for z in zip(*batch)]
            logits = net(x)
            ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            prob = logits.sigmoid()
            loss = (ce * v).sum() / v.sum().clamp_min(1) + 0.35 * (
                1 - (2 * (v * prob * y).sum() + 1) / ((v * (prob + y)).sum() + 1)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == steps:
                val_stats = evaluate(net, val, device, thresholds)
                for t in thresholds:
                    score = np.mean([route[str(t)]["iou"] for route in val_stats.values()])
                    if score > best:
                        best = score
                        torch.save(
                            {"weights": net.state_dict(), "threshold": t, "step": step}, out / "mask.pt"
                        )
                scores.append({"step": step, "batch_loss": float(loss.detach()), "validation": val_stats})
        net, threshold = load_model(out / "mask.pt")
        test = evaluate(net, cache(root, groups["test"]), device, [threshold])
    write_report(
        out / "metrics.json",
        {
            "seed": SEED,
            "steps": steps,
            "selected_step": torch.load(out / "mask.pt", weights_only=True)["step"],
            "parameters": sum(p.numel() for p in net.parameters()),
            "threshold": threshold,
            "validation": scores,
            "test": test,
            "pairs": {k: len(v) for k, v in groups.items()},
            "scenes": {k: sorted(v) for k, v in scenes.items()},
            "routes": {
                k: {route: sum(r["route"] == route for r in v) for route in ("yaw", "translation")}
                for k, v in groups.items()
            },
            "pairs_sha256": digest(root / "pairs.json"),
            "weights_sha256": digest(out / "mask.pt"),
            "vram": mem.report(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    train(args.pairs, args.output, args.steps)
