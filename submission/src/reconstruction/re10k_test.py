"""Resume the fixed-camera RE10K experiment on test shards only."""

from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from os import getpid
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .__main__ import BUDGET
from .re10k import Experiment, shard_captures
from .re10k_batch import catalogs, execute_batch, fetch_shard, open_results
from .re10k_geometry import TESTS


def contact_key(hashes):
    return sha256("".join(hashes).encode()).hexdigest()


def save_contact(captures, directory):
    hashes = [sha256(rgb).hexdigest() for rgb in captures.rgbs]
    key = contact_key(hashes)
    path = directory / f"{key}.jpg"
    if path.is_file():
        return key
    width, height, label = 192, 110, 18
    canvas = np.full((len(TESTS) * (height + label), 3 * width, 3), 248, dtype=np.uint8)
    for y, test in enumerate(TESTS):
        top = y * (height + label)
        cv2.putText(canvas, f"E{y + 1}", (4, top + 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (35, 35, 35), 1)
        for x, i in enumerate(range(test - 1, test + 2)):
            image = captures.rgbs[i]
            ratio = min(width / image.shape[1], height / image.shape[0])
            size = round(ratio * image.shape[1]), round(ratio * image.shape[0])
            thumbnail = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            left = x * width + (width - size[0]) // 2
            image_y = top + label + (height - size[1]) // 2
            canvas[image_y:image_y + size[1], left:left + size[0]] = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise OSError("Could not encode the inspection contact sheet.")
    temporary = path.with_suffix(f".{getpid()}.part")
    temporary.write_bytes(encoded)
    temporary.replace(path)
    return key


def load_test_catalog(catalog):
    return next(item for item in catalogs(catalog) if item[0] == "test")


def load_protocol(output, catalog, model):
    with closing(sqlite3.connect(output / "results.sqlite", timeout=30)) as db:
        protocol = json.loads(db.execute("SELECT json FROM protocol").fetchone()[0])
    if model != protocol["model"]:
        raise ValueError("Use the DA3 snapshot already frozen for this experiment.")
    for file, digest in protocol["source_sha256"].items():
        if sha256((catalog / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"The original catalog file {file} has changed.")
    for file, digest in protocol["code_sha256"].items():
        if sha256(Path(__file__).with_name(file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"The original benchmark implementation {file} has changed.")
    return protocol


class InspectionExperiment(Experiment):
    def __init__(self, checkpoint, memory, contacts):
        super().__init__(checkpoint, memory)
        self.contacts = contacts

    def evaluate(self, captures):
        key = save_contact(captures, self.contacts)
        return super().evaluate(captures) | {"inspection_contact": key}


def evaluate(args, protocol):
    import torch
    from .cuda import MemoryBudget

    split, all_shards, missing = load_test_catalog(args.catalog)
    shards = {name: ids for name, ids in all_shards.items()
              if int(Path(name).stem) % args.workers == args.worker}
    priority = {}
    if args.priority_shards:
        wanted = set(json.loads(args.priority_shards.read_text()))
        if not wanted <= all_shards.keys():
            raise ValueError("A priority shard is outside the official test index.")
        priority = {name: ids for name, ids in shards.items() if name in wanted}
    runtime = args.output / f"test-worker-{args.worker}.json"
    with closing(open_results(args.output / "results.sqlite", protocol)) as db:
        with MemoryBudget(BUDGET) as memory, TemporaryDirectory(prefix="test-", dir=args.output) as scratch:
            # Keep two independent workers within the overall device budget.
            allowance = min(memory.allowance, 6_000_000_000)
            torch.cuda.set_per_process_memory_fraction(allowance / memory.total, 0)
            memory.allowance = allowance
            experiment = InspectionExperiment(args.model, memory, args.contacts)
            status = "interrupted"
            try:
                if priority:
                    execute_batch(db, experiment, [(split, priority, missing)], Path(scratch), args.cache)
                for attempt in range(3):
                    execute_batch(db, experiment, [(split, shards, missing)], Path(scratch), args.cache)
                    failed = set(name for (name,) in db.execute(
                        "SELECT shard FROM shard_failures WHERE split = 'test'",
                    ))
                    if not failed.intersection(shards):
                        status = "completed"
                        break
                    print(f"Retry checkpoint {attempt + 1}: {len(failed.intersection(shards))} shards", flush=True)
                else:
                    status = "shard_failures"
            finally:
                write_report(runtime, {"status": status, "split": "test", "worker": args.worker,
                                       "assigned_shards": len(shards), "vram": memory.report()})


def backfill(args):
    import torch

    _, shards, _ = load_test_catalog(args.catalog)
    with closing(sqlite3.connect(args.output / "results.sqlite", timeout=30)) as db:
        earlier = db.execute("""
            SELECT shard, id, json FROM scenes
            WHERE split = 'test' AND status = 'completed' ORDER BY shard, id
        """).fetchall()
    required = {}
    for shard, clip, encoded in earlier:
        record = json.loads(encoded)
        key = contact_key([view["rgb_sha256"] for view in record["views"]])
        if not (args.contacts / f"{key}.jpg").is_file():
            required.setdefault(shard, {})[clip] = key
    with TemporaryDirectory(prefix="test-rgb-", dir=args.output) as scratch:
        for shard, clips in required.items():
            path = fetch_shard("test", shard, Path(scratch), args.cache)
            try:
                payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if {row["key"] for row in payload} != shards[shard]:
                    raise ValueError(f"Source scene IDs changed in {shard}.")
                for row in payload:
                    clip = row["key"]
                    if clip in clips:
                        key = save_contact(shard_captures(row), args.contacts)
                        if key != clips[clip]:
                            raise ValueError(f"The fixed camera images for {clip} have changed.")
                print(f"{shard}: {len(clips)} prior clips", flush=True)
            finally:
                (Path(scratch) / shard).unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2))
    parser.add_argument("--priority-shards", type=Path)
    parser.add_argument("--backfill", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("Worker index must be smaller than workers.")
    cv2.setNumThreads(1)
    protocol = load_protocol(args.output, args.catalog, args.model)
    args.contacts.mkdir(parents=True, exist_ok=True)
    if args.backfill:
        backfill(args)
    else:
        evaluate(args, protocol)


if __name__ == "__main__":
    main()
