"""Download or verify the two official checkpoints used in the meadow."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--with-village", action="store_true", help="Also include the depth checkpoint for the village pilot")
    args = parser.parse_args()

    evidence = Path(__file__).with_name("evidence")
    inputs = evidence.parent / "inputs"
    anchor = json.loads((inputs / "anchor-config.json").read_text())
    generation = json.loads((evidence / "small/world-generation.json").read_text())
    checkpoints = (
        ("SDXL", "stabilityai/stable-diffusion-xl-base-1.0",
         "462165984030d82259a11f4367a4eed129e94a7b",
         ["model_index.json", "scheduler/*.json", "tokenizer/*", "tokenizer_2/*"]
         + [f"{key}/config.json" for key in ("text_encoder", "text_encoder_2", "unet", "vae")],
         anchor["model_files"]),
        ("DA2", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
         "4eab4cf1983c2801c515804005214de56a4b67cc",
         ["config.json"],
         {"model.safetensors": generation["depth_weights"],
          "preprocessor_config.json": "533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063"}),
    )
    if args.with_village:
        checkpoints += (("DA2-small", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
                         "fd2c22027eaf20374204f14099b8341e1925ad39", ["config.json"],
                         {"model.safetensors": "ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124",
                          "preprocessor_config.json": "533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063"}),)
    for folder, repo, revision, configs, expected in checkpoints:
        path = args.directory / folder
        if args.download:
            from huggingface_hub import snapshot_download

            snapshot_download(repo, revision=revision, allow_patterns=configs + list(expected), local_dir=path)
        for name, digest in expected.items():
            if not (path / name).is_file() or sha256(path / name) != digest:
                parser.error(f"Missing or different model file: {path / name}")
        print(f"Verified {repo}")


if __name__ == "__main__":
    main()
