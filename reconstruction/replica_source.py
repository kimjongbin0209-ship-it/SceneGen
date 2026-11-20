"""Fetch selected files from the iMAP/NICE-SLAM Replica RGB-D release."""

from argparse import ArgumentParser
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import json
import re
import zipfile

import cv2
import numpy as np


ARCHIVE = "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"
SCENES = ("room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4")
MAGS = {"Apartment-0": "1QE28hqLz--6QYis_Mga-8BreljMOPITG", "Hotel-0": "1erqTCfXgxfROpqrGzEqRjtZVDmPS18jh"}
MAGS_RELEASE = "ReplicaMultiAgent Plus"


def mags_archive(scene):
    return f"https://drive.usercontent.google.com/download?id={MAGS[scene]}&export=download&confirm=t"


class RangeArchive(io.RawIOBase):
    """Seekable read-only source for ZIP directory and member reads."""

    def __init__(self, url=ARCHIVE):
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.url = url
        self.position = 0
        self.block_size = 512 * 1024
        self.blocks = OrderedDict()
        self.transferred = 0
        with self.session.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=(12, 30)) as result:
            result.raise_for_status()
            match = re.fullmatch(r"bytes 0-0/(\d+)", result.headers.get("Content-Range", ""))
            if result.status_code != 206 or match is None:
                raise OSError("Replica server did not return the requested byte range.")
            self.size = int(match.group(1))
            self.etag = result.headers.get("ETag")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        if position < 0:
            raise OSError("Negative archive position.")
        self.position = position
        return position

    def close(self):
        self.session.close()
        super().close()

    def block(self, key):
        if key not in self.blocks:
            start = key * self.block_size
            stop = min(self.size, start + self.block_size) - 1
            headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
            if self.etag:
                headers["If-Range"] = self.etag
            with self.session.get(self.url, headers=headers, stream=True, timeout=(12, 45)) as result:
                result.raise_for_status()
                expected = f"bytes {start}-{stop}/{self.size}"
                if result.status_code != 206 or result.headers.get("Content-Range") != expected:
                    raise OSError(f"Unexpected Replica byte range for {start}–{stop}.")
                data = result.raw.read(stop - start + 1)
            if len(data) != stop - start + 1:
                raise OSError("Short Replica archive read.")
            self.transferred += len(data)
            self.blocks[key] = data
            if len(self.blocks) > 12:
                self.blocks.popitem(last=False)
        self.blocks.move_to_end(key)
        return self.blocks[key]

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        remaining = available if size < 0 else min(available, size)
        parts = []
        while remaining:
            key, offset = divmod(self.position, self.block_size)
            block = self.block(key)
            count = min(remaining, len(block) - offset)
            parts.append(block[offset:offset + count])
            remaining -= count
            self.position += count
        return b"".join(parts)


def member_prefix(archive, scene):
    end = f"{scene}/traj.txt"
    found = [name.removesuffix("traj.txt") for name in archive.namelist() if name.endswith(end)]
    if len(found) != 1:
        raise ValueError(f"Cannot find a unique trajectory for {scene}.")
    return found[0]


def extract(archive, member, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        payload = archive.read(member)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(destination)


def read_photo(path):
    photo = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if photo is None:
        raise ValueError(f"Cannot decode {path}.")
    return photo


def contact_sheet(tiles, indices, title, path):
    width, height, columns = 228, 150, 5
    panel = np.full((((len(tiles) + columns - 1) // columns) * height, columns * width, 3), 244, np.uint8)
    for i, (index, image) in enumerate(zip(indices, tiles, strict=True)):
        y, x = i // columns * height, i % columns * width
        panel[y:y+126, x:x+222] = image
        cv2.putText(panel, f"{title} {index:04d}", (x+5, y+144), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, (24, 24, 24), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), panel):
        raise OSError(path)


def scout(scene, root, step, explicit):
    path = root / scene
    with RangeArchive() as source, zipfile.ZipFile(source) as archive:
        prefix = member_prefix(archive, scene)
        extract(archive, f"{prefix}traj.txt", path / "traj.txt")
        count = len((path / "traj.txt").read_text().splitlines())
        indices = explicit or list(range(0, count, step))
        tiles = []
        for index in indices:
            name = f"frame{index:06d}.jpg"
            file = path / "scout" / name
            extract(archive, f"{prefix}results/{name}", file)
            tiles.append(cv2.resize(read_photo(file), (222, 126), interpolation=cv2.INTER_AREA))
        print(scene, count, f"{source.transferred / 2**20:.1f} MiB read", flush=True)
    contact_sheet(tiles, indices, scene, path / ("detail.jpg" if explicit else "overview.jpg"))


def agents(archive):
    return {name.split("/")[-2]: name.removesuffix("groundtruth.txt")
            for name in archive.namelist()
            if name.endswith("/groundtruth.txt") and re.fullmatch(r"[a-z_0-9]+_part[1-4]", name.split("/")[-2])}


def scout_mags(scene, root, step, explicit, agent):
    with RangeArchive(mags_archive(scene)) as source, zipfile.ZipFile(source) as archive:
        selected = agents(archive)
        if agent:
            selected = {agent: selected[agent]}
        for name, prefix in sorted(selected.items()):
            directory = root / scene / name
            for item in ("groundtruth.txt", "intrinsics.txt"):
                extract(archive, prefix + item, directory / item)
            count = len((directory / "groundtruth.txt").read_text().splitlines())
            indices = explicit or list(range(0, count, step))
            tiles = []
            for index in indices:
                item = f"{index:06d}.png"
                local = directory / "scout" / item
                extract(archive, f"{prefix}rgb/{item}", local)
                tiles.append(cv2.resize(read_photo(local), (222, 126), interpolation=cv2.INTER_AREA))
            contact_sheet(tiles, indices, name, directory / ("detail.jpg" if explicit else "overview.jpg"))
            print(scene, name, count, f"{source.transferred / 2**20:.1f} MiB read", flush=True)


def fetch(plan_file, root):
    plan = json.loads(plan_file.read_text())
    scene = plan["scene"]
    indices = plan["input_indices"] + plan["inspection_indices"]
    if len(plan["input_indices"]) != 9 or len(plan["inspection_indices"]) != 4 or len(set(indices)) != 13:
        raise ValueError("The fixed split must contain nine inputs and four independent inspections.")
    if plan.get("release") == MAGS_RELEASE:
        agent = plan["agent"]
        path = root / scene / agent
        with RangeArchive(mags_archive(scene)) as source, zipfile.ZipFile(source) as archive:
            prefix = agents(archive)[agent]
            for item in ("groundtruth.txt", "intrinsics.txt"):
                extract(archive, prefix + item, path / item)
            for index in sorted(indices):
                for modality in ("rgb", "depth"):
                    name = f"{modality}/{index:06d}.png"
                    cached_rgb = path / "scout" / f"{index:06d}.png"
                    destination = path / name
                    if modality == "rgb" and cached_rgb.is_file() and not destination.is_file():
                        destination.parent.mkdir(exist_ok=True)
                        destination.write_bytes(cached_rgb.read_bytes())
                    else:
                        extract(archive, prefix + name, destination)
            print(scene, agent, f"{source.transferred / 2**20:.1f} MiB read", flush=True)
        return
    if scene not in SCENES:
        raise ValueError(f"Unsupported Replica scene {scene}.")
    path = root / scene
    with RangeArchive() as source, zipfile.ZipFile(source) as archive:
        prefix = member_prefix(archive, scene)
        extract(archive, f"{prefix}traj.txt", path / "traj.txt")
        for index in sorted(indices):
            for name in (f"frame{index:06d}.jpg", f"depth{index:06d}.png"):
                extract(archive, f"{prefix}results/{name}", path / "results" / name)
        print(scene, f"{source.transferred / 2**20:.1f} MiB read", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    browse = sub.add_parser("scout")
    browse.add_argument("root", type=Path)
    browse.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    browse.add_argument("--step", type=int, default=140)
    browse.add_argument("--indices", nargs="+", type=int)
    mags = sub.add_parser("scout-mags")
    mags.add_argument("root", type=Path)
    mags.add_argument("--scenes", nargs="+", choices=MAGS, default=list(MAGS))
    mags.add_argument("--step", type=int, default=95)
    mags.add_argument("--indices", nargs="+", type=int)
    mags.add_argument("--agent")
    selected = sub.add_parser("fetch")
    selected.add_argument("plan", type=Path)
    selected.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.plan, args.root)
    elif args.command == "scout":
        with ThreadPoolExecutor(max_workers=4) as workers:
            jobs = [workers.submit(scout, scene, args.root, args.step, args.indices) for scene in args.scenes]
            for job in jobs:
                job.result()
    else:
        with ThreadPoolExecutor(max_workers=2) as workers:
            jobs = [workers.submit(scout_mags, scene, args.root, args.step, args.indices, args.agent)
                    for scene in args.scenes]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
