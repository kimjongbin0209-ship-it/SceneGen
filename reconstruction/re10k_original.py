"""Attempt the official source videos for RE10K clips absent from the RGB release."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from pose_validation.datasets import checked_frame
from pose_validation.geometry import LONG_EDGE
from .__main__ import BUDGET
from .re10k import Captures, Experiment, frame_indices
from .re10k_batch import catalogs


OFFICIAL = "https://storage.googleapis.com/realestate10k-public-files/RealEstate10K.tar.gz"


def video_id(url):
    address = urlparse(url)
    ids = parse_qs(address.query).get("v", [])
    key = ids[0] if ids else ""
    if address.hostname not in {"www.youtube.com", "youtube.com"} or not re.fullmatch(r"[\w-]{11}", key, re.ASCII):
        raise ValueError("Unsupported video reference in the official archive.")
    return key


def missing_metadata(catalog, output):
    if output.is_file():
        with gzip.open(output, "rt") as stream:
            return json.load(stream)
    missing = {split: ids for split, _, ids in catalogs(catalog)}
    groups = defaultdict(list)
    with subprocess.Popen(["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "300",
                           "--", OFFICIAL], stdout=subprocess.PIPE) as fetch:
        with tarfile.open(fileobj=fetch.stdout, mode="r|gz") as archive:
            for item in archive:
                path = PurePosixPath(item.name)
                split = path.parent.name
                if not (item.isfile() and path.suffix == ".txt" and path.stem in missing.get(split, ())):
                    continue
                with archive.extractfile(item) as stream:
                    url, *rows = stream.read().decode().splitlines()
                groups[video_id(url)].append({"split": split, "id": path.stem, "rows": rows})
        if fetch.wait() != 0:
            raise RuntimeError("The official archive transfer did not complete.")
    if sum(map(len, groups.values())) != sum(map(len, missing.values())):
        raise ValueError("Could not recover all requested camera tables from the official archive.")
    temporary = output.with_suffix(".part")
    with gzip.open(temporary, "wt", compresslevel=3) as stream:
        json.dump(groups, stream, separators=(",", ":"))
    temporary.replace(output)
    return groups


def fetch_video(args, key, target):
    url = f"https://www.youtube.com/watch?v={key}"
    return subprocess.run(
        [args.yt_python, str(args.yt_dlp), "--quiet", "--no-warnings", "--ignore-config", "--no-cache-dir",
         "--no-playlist", "--sleep-requests", "1", "--socket-timeout", "12", "--retries", "0",
         "--max-filesize", "150M", "-f", "bv[height<=480][protocol=https]", "-o", str(target), "--", url],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=125,
    )


def video_captures(video, rows):
    raw = np.loadtxt(rows, dtype=float, ndmin=2)
    fps = video.get(cv2.CAP_PROP_FPS)
    if raw.shape[1] != 19 or not (np.isfinite(fps) and fps > 0):
        raise ValueError("Invalid official camera table or video frame rate.")
    frames, rgbs = [], []
    for i in frame_indices(len(raw)):
        row = raw[i]
        timestamp = int(row[0])
        time_ms = timestamp / 1000
        frame_number = round(time_ms * fps / 1000)
        if not video.set(cv2.CAP_PROP_POS_FRAMES, frame_number):
            raise ValueError(f"Cannot seek to official timestamp {timestamp}.")
        ok, image = video.read()
        actual_ms = video.get(cv2.CAP_PROP_POS_MSEC)
        if not ok or abs(time_ms - actual_ms) > 0.65 * 1000 / fps:
            raise ValueError(f"No decoded frame at official timestamp {timestamp}.")
        height, width = image.shape[:2]
        scale = LONG_EDGE / max(width, height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        if size != (width, height):
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        w, h = size
        fx, fy, cx, cy = row[1:5]
        k = np.array([[w * fx, 0, w * cx], [0, h * fy, h * cy], [0, 0, 1]])
        frames.append(checked_frame(str(timestamp), str(timestamp), k, row[7:].reshape(3, 4), size))
        rgbs.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return Captures(frames, rgbs)


def assess_source(key, reporter, clips, args, experiment):
    output = args.output / "clips"
    pending = [clip for clip in clips if not (output / f"{clip['id']}.json").is_file()]
    if not pending:
        write_report(reporter, {"status": "processed", "clips": len(clips)})
        return

    with TemporaryDirectory(prefix="video-", dir=args.output) as scratch:
        path = Path(scratch) / "source"
        try:
            fetched = fetch_video(args, key, path)
        except subprocess.TimeoutExpired:
            write_report(reporter, {"status": "download_timeout", "clips": len(pending)})
            return
        if fetched.returncode or not path.is_file():
            error = next((line for line in fetched.stderr.splitlines() if line.startswith("ERROR")), "")
            private = any(reason in error.casefold() for reason in ("private video", "video is unavailable", "removed"))
            write_report(reporter, {"status": "rgb_unavailable" if private else "download_error", "clips": len(pending),
                                    "reason": error or "No usable stream within the download limit."})
            return
        video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            for clip in pending:
                try:
                    record = experiment.evaluate(video_captures(video, clip["rows"]))
                except (ValueError, cv2.error) as exc:
                    record = {"status": "unscorable", "reason": str(exc)}
                record.update(scene=clip["id"], split=clip["split"], source="official original")
                write_report(output / f"{clip['id']}.json", record)
                print(f"{clip['split']}/{clip['id']} {record['status']}", flush=True)
        finally:
            video.release()
    write_report(reporter, {"status": "processed", "clips": len(clips)})


def main():
    from .cuda import MemoryBudget

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--yt-dlp", type=Path, required=True, help="Path to the yt-dlp Python archive.")
    parser.add_argument("--yt-python", default="python3")
    parser.add_argument("--model", default="depth-anything/DA3METRIC-LARGE")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    states = args.output / "sources"
    states.mkdir(parents=True, exist_ok=True)
    groups = missing_metadata(args.catalog, args.output / "official-missing-cameras.json.gz")
    with MemoryBudget(BUDGET) as memory:
        experiment = Experiment(args.model, memory)
        ordered = sorted(groups, key=lambda key: ("test" not in {entry["split"] for entry in groups[key]}, key))
        for key in ordered:
            reporter = states / f"{key}.json"
            state = json.loads(reporter.read_text())["status"] if reporter.is_file() else None
            if state not in {"processed", "rgb_unavailable"}:
                assess_source(key, reporter, groups[key], args, experiment)
                print(key, json.loads(reporter.read_text())["status"], flush=True)
    write_report(args.output / "runtime.json", memory.report())


if __name__ == "__main__":
    main()
