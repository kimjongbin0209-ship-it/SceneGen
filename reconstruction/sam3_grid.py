"""Point-prompted SAM 3 instance masks for the harbor boundary comparison."""

from functools import partial
from hashlib import sha256
from importlib.metadata import version

import numpy as np

REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
FILES = {
    "model.safetensors": "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a",
    "config.json": "4616385e4b21f2e5e22c875b65679185cbccfa95de42542b9166f7dc3d57160f",
    "processor_config.json": "6420cf2671fa9309ea95bc0144a8b9861666d1c5f43c8db09e410dacda974fce",
}


def load_grid_generator(folder, device, settings):
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    for name, expected in FILES.items():
        checksum = sha256()
        with (folder / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                checksum.update(block)
        if checksum.hexdigest() != expected:
            raise ValueError(f"Unexpected SAM 3 file checksum for {name}.")
    processor = Sam3TrackerProcessor.from_pretrained(folder, local_files_only=True)
    model, info = Sam3TrackerModel.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32, output_loading_info=True
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"SAM 3 tracker loading failed: {key} = {info[key]}")
    model = model.eval().to(device)
    return partial(point_grid_masks, model=model, processor=processor, settings=settings), {
        "model": "sam3",
        "model_id": "facebook/sam3",
        "revision": REVISION,
        "config": type(model).__name__,
        "checkpoint_sha256": FILES["model.safetensors"],
        "file_hashes": FILES,
        "transformers_version": version("transformers"),
        "nms_iou": 0.7,
        "stability_logit_offset": 1.0,
        "image_encoder_size": processor.target_size,
    }


def point_grid_masks(rgb, *, model, processor, settings):
    import torch
    from torchvision.ops import masks_to_boxes, nms

    height, width = rgb.shape[:2]
    side = settings["points_per_side"]
    unit = (np.arange(side, dtype=np.float32) + 0.5) / side
    xy = np.stack(np.meshgrid(unit * width, unit * height), axis=-1).reshape(1, side**2, 1, 2)
    inputs = processor(images=rgb, input_points=xy.tolist(), return_tensors="pt").to(model.device)
    # Match SAM 2's square model input and cover both full axes of a rectangular source image.
    points = inputs.input_points
    image_embeddings = model.get_image_embeddings(inputs.pixel_values)
    masks, scores = [], []
    for batch in points.split(settings["points_per_batch"], dim=1):
        result = model(image_embeddings=image_embeddings, input_points=batch, multimask_output=True)
        logits = processor.post_process_masks(result.pred_masks, [[height, width]], binarize=False)[0]
        logits = logits.flatten(0, 1)
        iou = result.iou_scores.flatten()
        stable = (logits > 1).sum((-2, -1)) / (logits > -1).sum((-2, -1)).clamp_min(1)
        keep = (iou > settings["pred_iou_thresh"]) & (stable >= settings["stability_score_thresh"])
        masks.append((logits[keep] > 0).cpu())
        scores.append(iou[keep].cpu())
    masks = torch.cat(masks)
    if not len(masks):
        return []
    selected = nms(masks_to_boxes(masks), torch.cat(scores), iou_threshold=0.7)
    return [{"area": int(mask.sum()), "segmentation": mask.numpy()} for mask in masks[selected]]
