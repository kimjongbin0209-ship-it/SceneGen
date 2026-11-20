"""Fetch just the RGB and reference-depth frames needed for the Replica LoRA pilot."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
import zipfile

import numpy as np

from pose_validation.__main__ import write_report
from .replica_source import RangeArchive, extract, member_prefix


SCENES = {
    "room0": ("train", "furnished living room with contemporary furniture and natural light"),
    "room1": ("train", "residential interior with contemporary furnishings"),
    "office0": ("train", "furnished office with desks, chairs and office equipment"),
    "office2": ("train", "office with desks, chairs and storage, neutral walls and indoor lighting"),
    "office3": ("dev", "furnished office and connected work areas, with desks and chairs"),
    "office4": ("dev", "workplace with desks, chairs and soft light"),
}


def choose_pairs(poses, split):
    count = 20 if split == "train" else 11
    keep = (0, 1, 2, 3, 4, 7, 10, 13, 16, 19) if split == "train" else (0, 2, 4, 6, 8, 10)
    anchors = np.linspace(40, len(poses) - 64, count, dtype=int)[list(keep)]
    centers, forwards = poses[:, :3, 3], poses[:, :3, 2]
    pairs = []
    for ref in anchors:
        targets = np.arange(ref + 5, min(ref + 61, len(poses)))
        distance = np.linalg.norm(centers[targets] - centers[ref], axis=1)
        angle = np.rad2deg(np.arccos(np.clip(forwards[targets] @ forwards[ref], -1, 1)))
        eligible = (distance > .055) & (distance < .70) & (angle < 32)
        for baseline in ((.12, .32, .50) if split == "train" else (.12, .32)):
            score = np.where(eligible, np.abs(distance - baseline) + .001 * angle, np.inf)
            best = np.argmin(score)
            if not np.isfinite(score[best]):
                break
            pairs.append((int(ref), int(targets[best])))
            eligible[best] = False
    return pairs


def fetch(output):
    plan, groups = [], []
    with RangeArchive() as remote, zipfile.ZipFile(remote) as archive:
        for name, (split, description) in SCENES.items():
            folder = output / "data" / name
            prefix = member_prefix(archive, name)
            trajectory = folder / "traj.txt"
            extract(archive, prefix + "traj.txt", trajectory)
            poses = np.loadtxt(trajectory).reshape(-1, 4, 4)
            pairs = choose_pairs(poses, split)
            prompt = f"Eye-level photo of the same {description}. Preserve the layout, furnishings and lighting across views."
            plan.append({"scene": name, "split": split, "release": "iMAP/NICE-SLAM Replica RGB-D",
                         "pairs": pairs, "prompt": prompt})
            remaining = {f"depth{a:06d}.png" for a, _ in pairs}
            remaining.update(f"frame{i:06d}.jpg" for pair in pairs for i in pair)
            for ref in dict.fromkeys(a for a, _ in pairs):
                files = {f"depth{ref:06d}.png", f"frame{ref:06d}.jpg"}
                files.update(f"frame{b:06d}.jpg" for a, b in pairs if a == ref)
                missing = [filename for filename in sorted(files & remaining)
                           if not (folder / "results" / filename).is_file()]
                if missing:
                    groups.append((prefix, folder, missing))
                remaining -= files
            print(name, split, len(pairs), "selected camera pairs", flush=True)
    archives = []
    worker_state = local()

    def fetch_group(entry):
        prefix, folder, files = entry
        if not hasattr(worker_state, "archive"):
            source = RangeArchive()
            archive = zipfile.ZipFile(source)
            worker_state.archive = archive
            archives.append((archive, source))
        for filename in files:
            extract(worker_state.archive, f"{prefix}results/{filename}", folder / "results" / filename)

    try:
        with ThreadPoolExecutor(max_workers=9) as pool:
            for i, _ in enumerate(pool.map(fetch_group, groups), start=1):
                if i % 8 == 0 or i == len(groups):
                    print(f"{i}/{len(groups)} missing frame groups recovered", flush=True)
    finally:
        for archive, source in archives:
            archive.close()
            source.close()
    write_report(output / "replica-scenes.json", plan)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    fetch(parser.parse_args().output)


if __name__ == "__main__":
    main()
