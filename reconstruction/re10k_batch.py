"""Stream an indexed RE10K release through Experiment 2 with resumable results."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
from pickle import UnpicklingError
import re
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .__main__ import BUDGET
from .re10k import Experiment, shard_captures


DATASET_URL = "https://huggingface.co/datasets/lhmd/re10k_torch"
REVISION = "cbced0a67d6bfb1d2bd4b7ccb72ca9f17ea4af0a"
SPLITS = ("test", "train")
ARMS = ("before", "after")


def catalogs(directory):
    official = {split: set() for split in SPLITS}
    for entry in (directory / "official-files.txt").read_text().splitlines():
        path = PurePosixPath(entry)
        if path.suffix == ".txt" and path.parent.name in official:
            official[path.parent.name].add(path.stem)
    for split in SPLITS:
        index = json.loads((directory / f"{split}-index.json").read_text())
        if not index or not set(index) <= official[split]:
            raise ValueError(f"The {split} index does not match the official roster.")
        shards = defaultdict(set)
        for scene, shard in index.items():
            if not re.fullmatch(r"\d{6}\.torch", shard):
                raise ValueError(f"Invalid shard name {shard!r}.")
            shards[shard].add(scene)
        yield split, shards, official[split] - index.keys()


def open_results(path, configuration):
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS protocol (json TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS scenes (
            split TEXT NOT NULL, id TEXT NOT NULL, shard TEXT, status TEXT NOT NULL, json TEXT,
            PRIMARY KEY (split, id)
        );
        CREATE INDEX IF NOT EXISTS scene_shard ON scenes(split, shard, status);
        CREATE TABLE IF NOT EXISTS shard_failures (
            split TEXT NOT NULL, shard TEXT NOT NULL, reason TEXT NOT NULL, PRIMARY KEY (split, shard)
        );
    """)
    previous = db.execute("SELECT json FROM protocol").fetchone()
    encoded = json.dumps(configuration, sort_keys=True)
    if previous is None:
        db.execute("INSERT INTO protocol VALUES (?)", (encoded,))
        db.commit()
    elif previous[0] != encoded:
        db.close()
        raise ValueError("The source checksums, model or code differ from this database's experiment.")
    return db


def fetch_shard(split, shard, scratch, cache):
    cached = cache / split / shard if cache else None
    if cached and cached.is_file():
        return cached
    output = scratch / shard
    address = f"{DATASET_URL}/resolve/{REVISION}/{split}/{shard}"
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "3", "--retry-max-time", "180", "--max-time", "150",
                    "--connect-timeout", "25", "--output", str(output), "--", address],
                   check=True)
    return output


def save_clip(db, split, clip, shard, status, record):
    with db:
        db.execute("INSERT OR REPLACE INTO scenes VALUES (?, ?, ?, ?, ?)",
                   (split, clip, shard, status, json.dumps(record, allow_nan=False, separators=(",", ":"))))


def execute_batch(db, experiment, catalog, scratch, cache):
    import torch

    for split, shards, _ in catalog:
        for shard, ids in sorted(shards.items()):
            finished = set(row[0] for row in db.execute(
                "SELECT id FROM scenes WHERE split = ? AND shard = ? AND status IN ('completed', 'unscorable')",
                (split, shard),
            ))
            remaining = ids - finished
            if not remaining:
                continue
            begin = perf_counter()
            try:
                file = fetch_shard(split, shard, scratch, cache)
                payload = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
                if {row["key"] for row in payload} != ids or len(payload) != len(ids):
                    raise ValueError("Shard scene IDs do not match the frozen index.")
                for row in payload:
                    clip = row["key"]
                    if clip not in remaining:
                        continue
                    try:
                        result = experiment.evaluate(shard_captures(row))
                    except (ValueError, cv2.error) as exc:
                        result = {"status": "unscorable", "reason": str(exc)}
                    save_clip(db, split, clip, shard, result["status"], result)
                    print(f"{split}/{clip} {result['status']} {result.get('seconds', 0):.2f} s", flush=True)
            except (subprocess.CalledProcessError, OSError, UnpicklingError, ValueError) as exc:
                with db:
                    db.execute("INSERT OR REPLACE INTO shard_failures VALUES (?, ?, ?)", (split, shard, str(exc)))
                print(f"{split}/{shard} unavailable: {exc}", flush=True)
            else:
                with db:
                    db.execute("DELETE FROM shard_failures WHERE split = ? AND shard = ?", (split, shard))
                print(f"{split}/{shard} {len(remaining)} clips in {perf_counter() - begin:.1f} s", flush=True)
            finally:
                (scratch / shard).unlink(missing_ok=True)


def summary(db):
    config = json.loads(db.execute("SELECT json FROM protocol").fetchone()[0])
    report = {"protocol": config, "splits": {}}
    for split in SPLITS:
        counts = dict(db.execute("SELECT status, count(*) FROM scenes WHERE split = ? GROUP BY status", (split,)))
        failures = dict(db.execute("SELECT shard, reason FROM shard_failures WHERE split = ?", (split,)))
        timings, paired = [], []
        for (encoded,) in db.execute("SELECT json FROM scenes WHERE split = ? AND status = 'completed'", (split,)):
            record = json.loads(encoded)
            timings.append(record["seconds"])
            paired.extend(record["inspection"])
        report["splits"][split] = {
            "clips": counts, "shard_failures": failures,
            "pending_rgb_clips": config["splits"][split]["rgb"] - counts.get("completed", 0) - counts.get("unscorable", 0),
            "median_scene_seconds": float(np.median(timings)) if timings else None,
            "all_scored_inspections": summarize_inspections([row for row in paired if row["tracks"]]),
            "well_supported_inspections": summarize_inspections([row for row in paired if row["well_supported"]]),
        }
    return report


def summarize_inspections(rows):
    total = sum(row["tracks"] for row in rows)
    errors = [row for row in rows if row["arms"]["before"]["paired_reprojection"]["tracks"] > 0]
    results = {}
    for name in ARMS:
        scores = [row["arms"][name] for row in rows]
        results[name] = {
            "covered_tracks": sum(score["covered_tracks"] for score in scores),
            "tracked_coverage": sum(score["covered_tracks"] for score in scores) / total if total else None,
            "mean_dense_coverage": float(np.mean([score["dense_render_coverage"] for score in scores])) if rows else None,
        }
        for field in ("median_px", "p90_px"):
            values = [row["arms"][name]["paired_reprojection"][field] for row in errors]
            results[name][f"mean_view_{field}"] = float(np.mean(values)) if values else None
    return {
        "views": len(rows), "views_with_paired_reprojection": len(errors), "tracks": total,
        "paired_reprojection_tracks": sum(row["arms"]["before"]["paired_reprojection"]["tracks"] for row in errors),
        "views_coverage_decreased": sum(row["arms"]["before"]["covered_tracks"] > row["arms"]["after"]["covered_tracks"]
                                        for row in rows),
        "lost": sum(row["lost"] for row in rows), "gained": sum(row["gained"] for row in rows),
        "lost_with_near_depth": sum(row["lost_with_near_depth"] for row in rows), "arms": results,
    }


def run(args):
    from .cuda import MemoryBudget

    cv2.setNumThreads(1)
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = list(catalogs(args.catalog))
    source_files = ["official-files.txt", *(f"{s}-index.json" for s in SPLITS)]
    code_files = ("re10k_batch.py", "re10k.py", "re10k_geometry.py", "cuda.py", "geometry.py")
    config = {
        "source": DATASET_URL, "revision": REVISION, "model": args.model,
        "splits": {split: {"rgb": sum(map(len, shards.values())), "missing_rgb": len(missing), "shards": len(shards)}
                   for split, shards, missing in catalog},
        "source_sha256": {name: sha256((args.catalog / name).read_bytes()).hexdigest() for name in source_files},
        "code_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in code_files},
    }
    with closing(open_results(args.output / "results.sqlite", config)) as db:
        for split, _, missing in catalog:
            with db:
                db.executemany("INSERT OR IGNORE INTO scenes VALUES (?, ?, NULL, 'rgb_absent_from_release', NULL)",
                               ((split, clip) for clip in sorted(missing)))
        with MemoryBudget(BUDGET) as memory, TemporaryDirectory(prefix="re10k-media-", dir=args.output) as scratch:
            experiment = Experiment(args.model, memory)
            execute_batch(db, experiment, catalog, Path(scratch), args.cache)
        write_report(args.output / "runtime.json", memory.report())
        write_report(args.output / "summary.json", summary(db))


def main():
    parser = ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    start = cmd.add_parser("run")
    start.add_argument("catalog", type=Path)
    start.add_argument("--output", type=Path, required=True)
    start.add_argument("--cache", type=Path, help="Use already downloaded {test,train}/NNNNNN.torch files.")
    start.add_argument("--model", default="depth-anything/DA3METRIC-LARGE")
    status = cmd.add_parser("summary")
    status.add_argument("database", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    else:
        with closing(sqlite3.connect(f"{args.database.resolve().as_uri()}?mode=ro", uri=True, timeout=30)) as db:
            print(json.dumps(summary(db), indent=2))


if __name__ == "__main__":
    main()
