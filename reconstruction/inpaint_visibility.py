"""Split each pair's edit mask into what the reference saw and what nobody saw, then rescore a sweep.

The guide is a reprojection of one reference frame, so an edit pixel is one of:

* ``seen``     - its ground-truth surface point is visible in the reference.  The colour exists;
                 the guide dropped it (DA3 depth error, splat gaps, the 13 px erosion).  Inpainting
                 should *recover* it, and RGB error against the target is a fair score.
* ``occluded`` - inside the reference frustum but behind a nearer surface (true disocclusion).
* ``outside``  - outside the reference frustum or behind its camera.
* ``nodepth``  - no valid target depth.

``occluded`` and ``outside`` must be *generated*; the target is one plausible answer among many,
so RGB error there rewards blur.  For them we report sharpness relative to the target and the
seam metrics instead.

Ground-truth depth is used only to label pixels for evaluation, never as an inference input.

    python -m reconstruction.inpaint_visibility PAIRS DATA --split dev \
        --sweep runs/inpainting/dev-sweep --output runs/inpainting/dev-visibility
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np

from pose_validation.__main__ import write_report
from .completion_geometry import depth_tolerance
from .inpaint_bench import bands, edge_error
from .lora import load_inputs, masked_depth, masked_rgb, pair_directory, pairs_from, release_cuda
from .lora_pairs import Frame, nice_frames, position
from .replica_source import read_photo


LABELS = {"preserved": 0, "seen": 1, "occluded": 2, "outside": 3, "nodepth": 4}
GENERATED = ("occluded", "outside")
SEAM_PX = 8


def visibility(reference, target, edit):
    """Label target pixels by whether their ground-truth surface point is visible in the reference."""
    ref_camera, camera = reference.camera, target.camera
    truth, ref_depth = target.read_depth(), reference.read_depth()
    valid = np.isfinite(truth) & (truth > .03)
    points = position(camera) + camera.rays()[valid] * truth[valid, None]
    uv, z = ref_camera.project(points)
    pixels = np.floor(np.nan_to_num(uv, nan=-1) + .5).astype(np.int64)
    inside = ((z > .03) & (pixels[:, 0] >= 0) & (pixels[:, 0] < ref_camera.width)
              & (pixels[:, 1] >= 0) & (pixels[:, 1] < ref_camera.height))
    sampled = np.zeros(len(z), np.float32)
    sampled[inside] = ref_depth[pixels[inside, 1], pixels[inside, 0]]
    seen = inside & (sampled > .03) & (np.abs(z - sampled) <= depth_tolerance(z))
    # In frustum, but the reference saw something nearer (or had no depth there).
    occluded = inside & ~seen
    labels = np.full(truth.shape, LABELS["nodepth"], np.uint8)
    flat = np.full(int(valid.sum()), LABELS["outside"], np.uint8)
    flat[occluded] = LABELS["occluded"]
    flat[seen] = LABELS["seen"]
    labels[valid] = flat
    labels[~edit] = LABELS["preserved"]
    return labels


def sharpness(image, mask):
    """Mean absolute Laplacian of grey levels (0-1) inside the mask: high-frequency detail."""
    if not mask.any():
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return float(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))[mask].mean())


def fetch_target_depth(data, rows):
    """Download the target-frame depth PNGs the LoRA pilot skipped (evaluation labels only)."""
    import zipfile

    from .replica_source import RangeArchive, extract, member_prefix

    wanted = {(row["scene"], row["target"]) for row in rows}
    missing = sorted((scene, index) for scene, index in wanted
                     if not (data / scene / "results" / f"depth{index:06d}.png").is_file())
    if not missing:
        return
    with RangeArchive() as remote, zipfile.ZipFile(remote) as archive:
        prefixes = {}
        for scene, index in missing:
            prefix = prefixes.setdefault(scene, member_prefix(archive, scene))
            extract(archive, f"{prefix}results/depth{index:06d}.png", data / scene / "results" / f"depth{index:06d}.png")
    print(len(missing), "target depth frames fetched", flush=True)


class Frames:
    """Reference and target frames of a pair: NICE-SLAM Replica (train/dev) or the test plans."""

    def __init__(self, data, test_data=None, test_plans=()):
        from .replica_completion import load_split

        self.data, self.test = data, {}
        for path in test_plans:
            plan, references, inspection, _, _ = load_split(test_data, path)
            self.test[plan["scene"]] = {view.index: Frame(view) for view in (*references, *inspection)}

    def __call__(self, row, *indices):
        if row["split"] == "test":
            return {index: self.test[row["scene"]][index] for index in indices}
        return nice_frames(self.data, row["scene"], set(indices))


def label_pairs(pairs, frames_for, rows, output):
    records = {}
    for row in rows:
        folder = pair_directory(pairs, row)
        _, edit = load_inputs(folder)
        frames = frames_for(row, row["reference"], row["target"])
        labels = visibility(frames[row["reference"]], frames[row["target"]], edit)
        path = output / "labels" / f"{row['id'].replace('/', '__')}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), labels):
            raise OSError(path)
        counts = {name: int((labels == code).sum()) for name, code in LABELS.items()}
        records[row["id"]] = {"labels": str(path.relative_to(output)), "pixels": counts,
                              "edit_fraction": {name: counts[name] / max(1, int(edit.sum()))
                                                for name in LABELS if name != "preserved"}}
    return records


def depth_scorer(frames_for, da3, reprojection=None, reprojection_band=None):
    """DA3 on a result, scale/offset fitted to ground truth on preserved pixels (evaluation only).

    Errors inside the edit regions then measure whether the inpainted pixels imply the right
    3D surface once the known part of the view is aligned: the error the 3DGS fusion inherits.
    """
    from depth_anything_3.api import DepthAnything3

    from .geometry import fit_depth, interior
    from .re10k import estimate_one

    from .inpaint_select import agreement
    from .lora_pairs import reference_geometry, reproject

    model = DepthAnything3.from_pretrained(str(da3)).eval().to("cuda")
    known = {}

    def reprojected(row):
        """The reference's DA3 depth reprojected into the target, as when the pair was built.

        This is what an inference-time selector can see (in a world: the rendered 3DGS depth);
        it never touches the target frame.
        """
        if row["id"] not in known:
            frames = frames_for(row, row["reference"], row["target"])
            source = reference_geometry(frames[row["reference"]], model)
            _, depth, keep = reproject(source, frames[row["target"]].camera, **reprojection)
            known[row["id"]] = depth, keep & (depth > .03)
        return known[row["id"]]

    def score(row, candidate, labels):
        frames = frames_for(row, row["target"])
        target = frames[row["target"]]
        truth = target.read_depth()
        raw = estimate_one(model, candidate, target.camera)
        try:
            depth, _ = fit_depth(raw, truth, (labels == LABELS["preserved"]) & interior(truth))
        except ValueError:
            return None
        generated = np.isin(labels, [LABELS[name] for name in GENERATED])
        inner = cv2.distanceTransform((labels != LABELS["preserved"]).astype(np.uint8), cv2.DIST_L2, 5)
        seam = (inner > 0) & (inner <= SEAM_PX) & interior(truth)
        preserved = (labels == LABELS["preserved"]) & interior(truth)
        # Inference-time proxy: how well the result's depth agrees with the locked geometry.
        # In the world pipeline the rendered 3DGS depth plays the role of ``truth`` here.
        selection = None
        if reprojection is not None:
            reference_depth, keep = reprojected(row)
            try:
                selection = agreement(raw, reference_depth, keep, band_px=reprojection_band)
            except ValueError:
                selection = float("inf")
        return {"selection_reprojected": selection,
                "preserved": masked_depth(depth, truth, preserved, relative=True),
                "seam": masked_depth(depth, truth, seam, relative=True),
                "seen": masked_depth(depth, truth, labels == LABELS["seen"], relative=True),
                "generated": masked_depth(depth, truth, generated, relative=True)}

    def close():
        nonlocal model
        del model
        release_cuda()

    return score, close


def rescore(pairs, sweeps, rows, records, output, depth=None):
    """Score every result of one or more bench folders; a repeated (pair, arm, seed) keeps the first."""
    lookup = {row["id"]: row for row in rows}
    arms, results, done = [], [], set()
    for sweep in sweeps:
        evaluation = json.loads((sweep / "evaluation.json").read_text())
        arms += [arm for arm in evaluation["arms"] if arm not in arms]
        for score in evaluation["evaluations"]:
            key = (score["id"], score["arm"], score["seed"])
            if score["id"] in records and key not in done:
                done.add(key)
                results.append((sweep, score))
    scores = []
    for sweep, score in results:
        folder = pair_directory(pairs, lookup[score["id"]])
        labels = cv2.imread(str(output / records[score["id"]]["labels"]), cv2.IMREAD_GRAYSCALE)
        target = cv2.cvtColor(read_photo(folder / "target.png"), cv2.COLOR_BGR2RGB)
        candidate = cv2.cvtColor(read_photo(sweep / score["file"]), cv2.COLOR_BGR2RGB)
        seen = labels == LABELS["seen"]
        generated = np.isin(labels, [LABELS[name] for name in GENERATED])
        entry = {key: score[key] for key in ("id", "arm", "seed")}
        entry["seen_rgb"] = masked_rgb(candidate, target, seen)
        entry["generated_rgb"] = masked_rgb(candidate, target, generated)
        target_sharp = sharpness(target, generated)
        entry["generated_sharpness"] = sharpness(candidate, generated)
        entry["target_generated_sharpness"] = target_sharp
        entry["generated_sharpness_ratio"] = (entry["generated_sharpness"] / target_sharp
                                              if target_sharp else None)
        entry["edge_gradient_error"] = score.get("edge_gradient_error")
        # The same seam metric on the ring of the *labelled* (original) mask, so pair sets with
        # different edit masks are compared on identical pixels.
        _, ring = bands(labels != LABELS["preserved"])
        entry["original_edge_error"] = edge_error(candidate, target, ring)
        if depth:
            entry["depth"] = depth(lookup[score["id"]], candidate, labels)
        scores.append(entry)
    if depth:
        # DA3 on the real target frame: the floor any inpainting can reach under this metric.
        arms.append("target")
        for pair_id in dict.fromkeys(s["id"] for s in scores):
            labels = cv2.imread(str(output / records[pair_id]["labels"]), cv2.IMREAD_GRAYSCALE)
            target = cv2.cvtColor(read_photo(pair_directory(pairs, lookup[pair_id]) / "target.png"),
                                  cv2.COLOR_BGR2RGB)
            scores.append({"id": pair_id, "arm": "target", "seed": None,
                           "depth": depth(lookup[pair_id], target, labels)})
    return arms, scores


METRICS = {
    "seen_rgb_mae": lambda s: s["seen_rgb"]["mae"],
    "generated_rgb_mae": lambda s: s["generated_rgb"]["mae"],
    "generated_sharpness_ratio": lambda s: s["generated_sharpness_ratio"],
    "edge_gradient_error": lambda s: s["edge_gradient_error"],
    "original_edge_error": lambda s: s["original_edge_error"],
    "preserved_depth_rel": lambda s: s["depth"]["preserved"]["relative_mae"],
    "seam_depth_rel": lambda s: s["depth"]["seam"]["relative_mae"],
    "seen_depth_rel": lambda s: s["depth"]["seen"]["relative_mae"],
    "generated_depth_rel": lambda s: s["depth"]["generated"]["relative_mae"],
    "generated_depth_within10": lambda s: s["depth"]["generated"]["within_10_percent"],
}


def select_seeds(arms, scores):
    """Best-of-N per pair from preserved-pixel depth agreement (reprojected depth when scored).

    Adds ``<arm>+select`` (lowest preserved depth error among seeds) next to each arm that has
    more than one seed, so it can be compared with the single-seed mean.
    """
    extra_arms, extra = [], []
    for arm in arms:
        groups = {}
        for score in scores:
            if score["arm"] == arm and score.get("depth"):
                groups.setdefault(score["id"], []).append(score)
        if not groups or max(map(len, groups.values())) < 2:
            continue
        extra_arms.append(f"{arm}+select")
        for group in groups.values():
            def signal(score):
                depth = score["depth"]
                value = depth.get("selection_reprojected")
                value = depth["preserved"]["relative_mae"] if value is None else value
                return np.inf if value is None else value

            best = min(group, key=signal)
            extra.append(best | {"arm": f"{arm}+select"})
    return extra_arms, extra


def summarize(arms, scores):
    summary = {}
    for arm in arms:
        entry = {}
        for metric, get in METRICS.items():
            values = []
            for score in scores:
                if score["arm"] != arm:
                    continue
                try:
                    value = get(score)
                except (KeyError, TypeError):
                    continue
                if value is not None:
                    values.append(value)
            if values:
                entry[metric] = {"mean": float(np.mean(values)), "n": len(values)}
        summary[arm] = entry
    return summary


def table(summary):
    columns = [m for m in METRICS if any(m in entry for entry in summary.values())]
    lines = ["| arm | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for arm, entry in summary.items():
        cells = [f"{entry[m]['mean']:.4f} (n={entry[m]['n']})" if m in entry else "-" for m in columns]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(args):
    rows, _ = pairs_from(args.pairs, required=(args.split,))
    rows = [row for row in rows if row["split"] == args.split]
    args.output.mkdir(parents=True, exist_ok=False)
    if args.split == "test" and not args.test_plans:
        raise ValueError("--split test needs --test-data and --test-plans.")
    frames_for = Frames(args.data, args.test_data, args.test_plans)
    if args.labels_from:
        # Score this pair set on another set's regions (e.g. a smaller-erosion guide judged on
        # the original edit mask).  Only pair IDs present in both are compared.
        previous = json.loads((args.labels_from / "visibility.json").read_text())["per_pair"]
        records = {key: value | {"labels": str((args.labels_from / value["labels"]).resolve())}
                   for key, value in previous.items() if key in {row["id"] for row in rows}}
        rows = [row for row in rows if row["id"] in records]
        for row in rows:
            # Share of each original region that this pair set now locks from the reprojection.
            _, edit = load_inputs(pair_directory(args.pairs, row))
            labels = cv2.imread(records[row["id"]]["labels"], cv2.IMREAD_GRAYSCALE)
            records[row["id"]]["now_locked"] = {
                name: float((~edit & (labels == code)).sum() / max(1, (labels == code).sum()))
                for name, code in LABELS.items() if name != "preserved"}
    else:
        if args.split != "test":
            fetch_target_depth(args.data, rows)
        records = label_pairs(args.pairs, frames_for, rows, args.output)
    fractions = {name: float(np.mean([r["edit_fraction"][name] for r in records.values()]))
                 for name in LABELS if name != "preserved"}
    if args.labels_from:
        locked = {name: float(np.mean([r["now_locked"][name] for r in records.values()]))
                  for name in LABELS if name != "preserved"}
        fractions |= {f"{name}_now_locked": value for name, value in locked.items()}
    report = {"split": args.split, "pairs": len(rows), "mean_edit_fraction": fractions, "per_pair": records}
    lines = ["Mean share of edit pixels: " + ", ".join(f"{k} {v:.3f}" for k, v in fractions.items())]
    if args.sweep:
        reprojection = None
        band = 24 if args.select_on == "reprojected-band" else None
        if args.select_on.startswith("reprojected"):
            settings = json.loads((args.pairs / "pairs.json").read_text()).get("reprojection", {})
            reprojection = {key: settings[key] for key in ("radius_px", "erode_px", "open_px") if key in settings}
        depth, close = depth_scorer(frames_for, args.da3, reprojection, band) if args.da3 else (None, None)
        arms, scores = rescore(args.pairs, args.sweep, rows, records, args.output, depth)
        if close:
            close()
            extra_arms, extra = select_seeds(arms, scores)
            arms, scores = arms + extra_arms, scores + extra
        report |= {"sweeps": [str(path) for path in args.sweep], "summary": summarize(arms, scores), "evaluations": scores}
        lines.append(table(report["summary"]))
    write_report(args.output / "visibility.json", report)
    (args.output / "summary.md").write_text("\n\n".join(lines) + "\n")
    print("\n\n".join(lines), flush=True)


def main():
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pairs", type=Path)
    parser.add_argument("data", type=Path, help="Replica scene folders with traj.txt and results/ (train/dev).")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--test-data", type=Path, help="ReplicaMultiAgent root for --split test.")
    parser.add_argument("--test-plans", type=Path, nargs="*", default=())
    parser.add_argument("--sweep", type=Path, nargs="+", help="inpaint_bench output folders to rescore by region.")
    parser.add_argument("--da3", type=Path, help="Also score DA3 depth of results in each region.")
    parser.add_argument("--select-on", choices=("truth", "reprojected", "reprojected-band"), default="truth",
                        help="Seed selection signal: target depth on preserved pixels, or the reference "
                             "depth reprojected into the target (inference-time, like rendered 3DGS depth).")
    parser.add_argument("--labels-from", type=Path, help="Reuse region labels from another visibility run.")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
