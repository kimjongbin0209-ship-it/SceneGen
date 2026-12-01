"""Download and verify the checkpoints used by the submitted scenes."""

import argparse
import hashlib
from pathlib import Path


CHECKPOINTS = (
    (
        "SDXL",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "462165984030d82259a11f4367a4eed129e94a7b",
        [
            "model_index.json", "scheduler/*.json", "tokenizer/*", "tokenizer_2/*",
            "text_encoder/config.json", "text_encoder_2/config.json",
            "unet/config.json", "vae/config.json",
        ],
        {
            "text_encoder/model.fp16.safetensors":
                "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd",
            "text_encoder_2/model.fp16.safetensors":
                "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4",
            "unet/diffusion_pytorch_model.fp16.safetensors":
                "83e012a805b84c7ca28e5646747c90a243c65c8ba4f070e2d7ddc9d74661e139",
            "vae/diffusion_pytorch_model.fp16.safetensors":
                "bcb60880a46b63dea58e9bc591abe15f8350bde47b405f9c38f4be70c6161e68",
        },
    ),
    (
        "DA2-small",
        "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        "fd2c22027eaf20374204f14099b8341e1925ad39",
        ["config.json"],
        {
            "model.safetensors": "ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124",
            "preprocessor_config.json": "533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
        },
    ),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--with-village", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    for name, repo, revision, configs, expected in CHECKPOINTS:
        directory = args.directory / name
        if args.download:
            from huggingface_hub import snapshot_download

            snapshot_download(repo, revision=revision,
                              allow_patterns=configs + list(expected), local_dir=directory)
        for file, digest in expected.items():
            path = directory / file
            if not path.is_file():
                parser.error(f"Missing model file: {path}")
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                parser.error(f"Model file differs from the pinned checkpoint: {path}")
        print(f"Verified {repo}")


if __name__ == "__main__":
    main()
