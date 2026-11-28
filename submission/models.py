"""Fetch or verify the checkpoints used by the Oxford reproduction."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing the three model directories")
    parser.add_argument("--download", action="store_true", help="Download the pinned model snapshots before verifying")
    args = parser.parse_args()

    evidence = Path(__file__).with_name("evidence") / "initial-run.json"
    run = json.loads(evidence.read_text(encoding="utf-8"))
    checkpoints = (
        (
            "SDXL",
            "stabilityai/stable-diffusion-xl-base-1.0",
            "462165984030d82259a11f4367a4eed129e94a7b",
            ["model_index.json", "scheduler/*.json", "tokenizer/*", "tokenizer_2/*"]
            + [f"{component}/{pattern}" for component in ("unet", "vae", "text_encoder", "text_encoder_2")
               for pattern in ("config.json", "*.fp16.safetensors")],
            "unet/diffusion_pytorch_model.fp16.safetensors",
            run["sdxl_unet_sha256"],
        ),
        (
            "DA3METRIC-LARGE",
            "depth-anything/DA3METRIC-LARGE",
            "4010e39f3634a45bc60553321fb49fb760bd594e",
            ["config.json", "model.safetensors"],
            "model.safetensors",
            run["da3_weights_sha256"],
        ),
        (
            "segmenter",
            "nvidia/segformer-b0-finetuned-ade-512-512",
            "489d5cd81a0b59fab9b7ea758d3548ebe99677da",
            ["config.json", "preprocessor_config.json", "model.safetensors"],
            "model.safetensors",
            run["ground_registration"]["weights_sha256"],
        ),
    )
    for folder, repo, revision, patterns, weight, expected in checkpoints:
        directory = args.directory / folder
        if args.download:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=repo, revision=revision, allow_patterns=patterns, local_dir=directory)
        path = directory / weight
        if not path.is_file():
            parser.error(f"Missing {path}. Run models.py with --download or use the matching model cache.")
        if sha256(path) != expected:
            parser.error(f"SHA-256 mismatch for {path}. Use the checkpoint listed in the original run.")
        print(f"Verified {repo} ({path})")


if __name__ == "__main__":
    main()
