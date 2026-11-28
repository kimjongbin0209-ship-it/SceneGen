"""Train adapters, generate a map-guided world, or render its saved Gaussians."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .data import coco_manifest, prepare_hypersim, prepare_pairs
from .evaluation import evaluate
from .layout import prompt_plan
from .run import VARIANTS, generate, project_plan, render_saved
from .training import STAGES, train


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def output(command, help_text):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--output", type=Path, required=True)
        return sub

    def picture_size(sub, default):
        sub.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), default=default)

    def planned(command, help_text):
        sub = output(command, help_text)
        sub.add_argument("plan", type=Path)
        picture_size(sub, None)
        return sub

    view_help = "Select camera position IDs or individual view IDs"
    project = planned("project", "Inspect semantic/depth projections on the CPU")
    project.add_argument("--views", nargs="+", help=view_help)
    prompt = output("prompt-plan", "Generate a map-free camera sweep from prompt and seed")
    prompt.add_argument("--prompt", required=True)
    prompt.add_argument("--negative-prompt", default="")
    prompt.add_argument("--seed", type=int, default=378)
    picture_size(prompt, (1024, 576))
    generation = planned("generate", "Generate and incrementally fuse a camera route")
    generation.add_argument("--views", nargs="+", help=view_help)
    generation.add_argument("--state", type=Path, help="Start from an existing world.npz with the same map")
    generation.add_argument("--sdxl", type=Path, required=True)
    generation.add_argument("--da3", type=Path, required=True, help="Local DA3METRIC-LARGE checkpoint")
    generation.add_argument("--variant", choices=VARIANTS, default="full")
    generation.add_argument("--grounding", type=Path)
    generation.add_argument("--grounding-strength", type=float, default=1.0)
    generation.add_argument("--geometry", type=Path)
    generation.add_argument("--steps", type=int, default=32)
    generation.add_argument("--cfg", type=float, default=5.0)
    generation.add_argument("--group-offload", action="store_true", help="Use block-level offload when GPU memory is tight")
    generation.add_argument("--low-vram", action="store_true", help="Stream individual SDXL layers and estimate depth on the CPU")
    generation.add_argument("--landmark-detector", type=Path, help="Local Grounding DINO checkpoint for map verification before fusion")
    generation.add_argument("--landmark-classifier", type=Path, help="Local CLIP checkpoint to disambiguate detected classes")
    generation.add_argument("--ground-segmenter", type=Path,
                            help="Local SegFormer checkpoint for independent ground-based depth registration")
    generation.add_argument("--separate-sky", action="store_true",
                            help="Reuse observed sky by ray direction and keep labeled sky out of depth fusion")
    generation.add_argument("--repair-holes", action="store_true",
                            help="Inpaint uncovered rays and fuse only supported additions to a saved world")
    generation.add_argument("--map-attempts", type=int, default=1, help="Deterministic candidate attempts per view with landmark verification")
    refine = planned("refine-repair", "Refine repaired Gaussian colors using a second SDXL completion")
    refine.add_argument("--initial", type=Path, required=True, help="Initial generation run directory")
    refine.add_argument("--repair", type=Path, required=True, help="Accepted repair run directory")
    refine.add_argument("--appearance", type=Path, required=True, help="Second repair run directory")
    refine.add_argument("--view", required=True)
    render = planned("render", "Render stored Gaussians at route or held-out cameras")
    render.add_argument("--state", type=Path, required=True)
    render.add_argument("--views", nargs="+", help=view_help)
    render.add_argument("--rgb-only", action="store_true", help="Write RGB images and coverage without per-view RGB-D arrays")
    viewer = planned("viewer", "Export an offline 3D viewer for saved Gaussians and camera positions")
    viewer.add_argument("--state", type=Path, required=True)
    viewer.add_argument("--anchor", type=Path, help="Add an optional RGB-D preview from a fused view folder")
    viewer.add_argument("--route", nargs="+", help="View IDs for the viewer's playback path")
    viewer.add_argument("--duration", type=float, default=12., help="Playback duration in seconds (default 12)")
    scoring = planned("evaluate", "Score renders using independent measurements")
    scoring.add_argument("--renders", type=Path, required=True)
    scoring.add_argument("--reference", type=Path, required=True)

    for command, help_text in (("prepare-coco", "Convert COCO instances and captions to a Stage A manifest"),
                               ("prepare-pairs", "Reproject registered RGB-D pairs with optional semantic maps")):
        sub = output(command, help_text)
        sub.add_argument("specification", type=Path)
    hypersim = output("prepare-hypersim", "Prepare scene-disjoint RGB-D pairs from the cached Hypersim frames")
    hypersim.add_argument("root", type=Path)
    hypersim.add_argument("--layouts", type=Path)
    hypersim.add_argument("--da3", type=Path, help="Also build conditions from DA3 estimated source depth")

    training = output("train", "Fine-tune the grounding, geometry, or joint adapters")
    training.add_argument("manifest", type=Path)
    training.add_argument("--stage", choices=STAGES, required=True)
    training.add_argument("--sdxl", type=Path, required=True)
    training.add_argument("--grounding", type=Path, help="Initialize from Stage A grounding weights")
    training.add_argument("--geometry", type=Path, help="Initialize from Stage B geometry weights")
    training.add_argument("--steps", type=int, default=500)
    training.add_argument("--interval", type=int, default=100)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--seed", type=int, default=378)
    training.add_argument("--train-samples", type=int, default=384)
    training.add_argument("--dev-samples", type=int, default=48)
    picture_size(training, (512, 512))

    args = parser.parse_args()
    command = args.command
    if getattr(args, "size", None) is not None and min(args.size) < 1:
        parser.error("Width and height must be positive.")
    if command in {"train", "generate"} and args.size is not None and any(side < 64 or side % 8 for side in args.size):
        parser.error("SDXL image dimensions must be at least 64 and divisible by 8.")
    if command == "prompt-plan":
        if not args.prompt.strip() or not 0 <= args.seed < 2**63:
            parser.error("Expected a nonempty prompt and a nonnegative 63-bit seed.")
        if any(side < 64 or side % 8 for side in args.size):
            parser.error("SDXL image dimensions must be at least 64 and divisible by 8.")
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(prompt_plan(args.prompt.strip(), args.negative_prompt, args.seed, args.size),
                      stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    elif command == "project":
        project_plan(args.plan, args.output, args.size, args.views)
    elif command == "generate":
        for group in VARIANTS[args.variant]:
            if getattr(args, group) is None:
                parser.error(f"{args.variant} requires --{group}.")
        if args.steps < 1 or not np.isfinite(args.cfg) or args.cfg < 1:
            parser.error("Generation requires positive steps and a finite CFG scale of at least 1.")
        if not np.isfinite(args.grounding_strength) or args.grounding_strength <= 0:
            parser.error("Grounding strength must be positive and finite.")
        if args.map_attempts < 1 or (args.map_attempts > 1 and args.landmark_detector is None):
            parser.error("Map attempts must be positive and multiple attempts require --landmark-detector.")
        if args.separate_sky and args.ground_segmenter is None:
            parser.error("--separate-sky requires --ground-segmenter.")
        if args.repair_holes and (args.state is None or args.variant == "no-memory"):
            parser.error("--repair-holes requires a saved world and a persistent variant.")
        generate(args)
    elif command == "refine-repair":
        from .refine import refine_repair

        refine_repair(args)
    elif command == "render":
        render_saved(args)
    elif command == "viewer":
        if not np.isfinite(args.duration) or args.duration <= 0:
            parser.error("The viewer duration must be positive and finite.")
        from .viewer import export_viewer

        export_viewer(args)
    elif command == "evaluate":
        evaluate(args)
    elif command == "train":
        if args.stage == "C" and (args.grounding is None or args.geometry is None):
            parser.error("Stage C requires trained Stage A and B weights.")
        if (min(args.train_samples, args.dev_samples, args.interval, args.steps) < 1
                or not np.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.seed < 2**63):
            parser.error("Training requires positive sizes, step counts and learning rate, and a nonnegative 63-bit seed.")
        train(args)
    elif command == "prepare-coco":
        coco_manifest(args.specification, args.output)
    elif command == "prepare-pairs":
        prepare_pairs(args.specification, args.output)
    elif command == "prepare-hypersim":
        prepare_hypersim(args.root, args.output, layouts=args.layouts, da3=args.da3)


if __name__ == "__main__":
    main()
