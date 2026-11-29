"""Export a saved Gaussian field as a binary 3DGS PLY for SuperSplat."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SH_DC = 0.28209479177387814
# The scene looks along +X with +Y up. Rotate it into a conventional -Z view.
VIEWER_ORDER = (2, 1, 0)
VIEWER_SIGN = np.array([1, 1, -1], dtype=np.float32)


def export(source, output, *, include_background=False):
    with np.load(source, allow_pickle=False) as scene:
        count = len(scene["means"])
        if "background_start" in scene and not include_background:
            count = int(scene["background_start"])
        means = scene["means"][:count, VIEWER_ORDER] * VIEWER_SIGN
        normals = scene["normals"][:count, VIEWER_ORDER] * VIEWER_SIGN
        covariances = scene["covars"][:count][:, VIEWER_ORDER][:, :, VIEWER_ORDER]
        covariances *= VIEWER_SIGN[:, None] * VIEWER_SIGN[None, :]
        colors = (scene["rgb"][:count] - 0.5) / SH_DC
        opacity = np.clip(scene["opacity"][:count], 1e-6, 1 - 1e-6)

    variance, axes = np.linalg.eigh(covariances)
    axes[:, :, 2] *= np.linalg.det(axes)[:, None]
    rotations = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    log_scale = 0.5 * np.log(np.maximum(variance, 1e-12))
    logits = np.log(opacity / (1 - opacity))
    vertices = np.column_stack((means, normals, colors, logits, log_scale, rotations)).astype("<f4")
    if len(vertices) == 0 or not np.isfinite(vertices).all():
        raise ValueError("The Gaussian field is empty or contains invalid attributes.")

    fields = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header.extend(f"property float {name}" for name in fields)
    header.append("end_header")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(stream)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-background", action="store_true")
    args = parser.parse_args()
    count = export(args.scene, args.output, include_background=args.include_background)
    print(f"{args.output}: {count:,} Gaussians")
