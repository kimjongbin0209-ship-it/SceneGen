"""Compare fixed RE10K test views, with RGB-reviewed doorway and ordinary intervals."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from pose_validation.__main__ import write_report
from .re10k_batch import summarize_inspections
from .re10k_test import contact_key


GROUPS = {"T": "threshold", "G": "ordinary", "U": "uncertain"}


def summarize(rows):
    return {
        "all": summarize_inspections(rows),
        "well_supported": summarize_inspections([row for row in rows if row["well_supported"]]),
    }


def run(database, index, labels, output):
    sample = {row["clip"]: row["contact"] for row in json.loads(index.read_text()).values()}
    annotations = json.loads(labels.read_text())
    if set(annotations) != {key for key in sample.values() if key is not None}:
        raise ValueError("Save RGB labels for every contact in the frozen sample.")
    if not all(len(marks) == 4 and set(marks) <= GROUPS.keys() for marks in annotations.values()):
        raise ValueError("A contact needs four RGB labels in E1–E4 order.")

    all_scores, selected = [], {name: [] for name in GROUPS.values()}
    in_crossing_clips = {"threshold": [], "ordinary": []}
    labelled_clips, label_counts = Counter(), Counter()
    peak = 0
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        protocol = json.loads(db.execute("SELECT json FROM protocol").fetchone()[0])
        test = protocol["splits"]["test"]
        split_counts = dict(db.execute("SELECT status, count(*) FROM scenes WHERE split='test' GROUP BY status"))
        failures = dict(db.execute("SELECT shard, reason FROM shard_failures WHERE split='test'"))
        rows = db.execute("SELECT id, status, json FROM scenes WHERE split='test' AND shard IS NOT NULL")
        for clip, status, encoded in rows:
            if clip in sample:
                labelled_clips[status] += 1
            if status != "completed":
                continue
            payload = json.loads(encoded)
            if len(payload["views"]) != 13 or len(payload["fusion"]) != 9 or len(payload["inspection"]) != 4:
                raise ValueError(f"Clip {clip} has different fixed-view counts.")
            scores = payload["inspection"]
            all_scores.extend(row for row in scores if row["tracks"] > 0)
            peak = max(peak, max(stage["sampled_device_peak_bytes"] for stage in payload["vram_stages"].values()))
            if clip in sample:
                key = contact_key([view["rgb_sha256"] for view in payload["views"]])
                if key != sample[clip]:
                    raise ValueError(f"RGB review for {clip} does not match the reconstruction frames.")
                marks = annotations[key]
                for letter, score in zip(marks, scores, strict=True):
                    label = GROUPS[letter]
                    label_counts[label] += 1
                    if score["tracks"] > 0:
                        selected[label].append(score)
                        if "T" in marks and label in in_crossing_clips:
                            in_crossing_clips[label].append(score)

    attempted = split_counts.get("completed", 0) + split_counts.get("unscorable", 0)
    write_report(output, {
        "test_rgb_clips": test["rgb"], "test_without_rgb": test["missing_rgb"],
        "all_accessible_clips_attempted": attempted == test["rgb"] and not failures,
        "completed": split_counts.get("completed", 0), "unscorable": split_counts.get("unscorable", 0),
        "pending": test["rgb"] - attempted, "shard_failures": failures,
        "sample_scene_counts": dict(labelled_clips), "sample_size": len(sample),
        "sample_pending": len(sample) - sum(labelled_clips.values()),
        "sample_inspection_label_counts": dict(label_counts),
        "peak_device_mib": peak / 2**20, "full_test": summarize(all_scores),
        "rgb_reviewed_sample": {group: summarize(rows) for group, rows in selected.items()},
        "within_crossing_clips": {group: summarize(rows) for group, rows in in_crossing_clips.items()},
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.database, args.index, args.labels, args.output)


if __name__ == "__main__":
    main()
