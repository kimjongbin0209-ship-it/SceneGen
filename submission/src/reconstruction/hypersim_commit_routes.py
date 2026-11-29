"""Additional source frames for training and an unseen-route audit on the existing scenes."""

import argparse
import json
from pathlib import Path

from . import hypersim_fusion as baseline
from . import hypersim_layered_fusion as layered
from . import hypersim_layered_views as views

OUT = baseline.ROOT / "hypersim-commit-rank"


def extra_rows():
    split = json.loads(baseline.GATE.read_text())["split"]
    for group, frames in (("train", (6, 72)), ("test", (24, 72))):
        for s in split[group]:
            for i in frames:
                yield group, s, i, OUT / "extra" / group / s / f"{i:04}"


def heldout_rows():
    for s in json.loads(baseline.GATE.read_text())["split"]["test"]:
        for i in (36, 84):
            yield "test", s, i, OUT / "heldout" / "test" / s / f"{i:04}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "generate", "estimate", "features"])
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="mps")
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    records = heldout_rows if args.holdout else extra_rows
    if args.stage == "prepare":
        views.prepare(records())
    elif args.stage == "generate":
        baseline.generate(args, records())
    elif args.stage == "estimate":
        baseline.estimate(args, records())
    else:
        for sp, s, i, p in records():
            if not (p / "ranking.npz").exists() and (p / "depth-2.npz").exists():
                layered.features(sp, s, i, p)
