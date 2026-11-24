"""Export the accepted native surfaces with the original-resolution image textures."""

import json

import numpy as np
import trimesh
from PIL import Image

from .harbor_dense_capture import write_json
from .harbor_map_patrol import camera
from .harbor_native_references import OUT as REFS
from .harbor_native_world import OUT, SOURCES, STRIDE
from .town import load_world


def export():
    cloud, _ = load_world(OUT / "world.npz")
    scene = trimesh.Scene()
    pose = json.loads((OUT / "route.json").read_text())["completion_pose"]
    entries = [
        (
            n,
            REFS / (n + ".png"),
            json.loads((REFS / (n + ".json")).read_text())["pose"],
            STRIDE,
        )
        for n in SOURCES
    ]
    entries.append(("middle", OUT / "middle-inpaint.png", pose, 2))
    counts = {}
    for i, (name, path, pose, step) in enumerate(entries):
        image = Image.open(path).convert("RGB")
        cam = camera(pose).resized(*image.size)
        points = cloud.means[(cloud.sources & (1 << i)) != 0]
        uv, z = cam.project(points)
        # A shared point can fall off this source's lattice. Triangulate only actual neighboring texels.
        pixels = np.rint(uv).astype(int)
        good = (abs(uv - pixels).max(1) < 0.01) & ((pixels % step) == step // 2).all(1)
        points, uv, z, pixels = points[good], uv[good], z[good], pixels[good]
        gx, gy = (pixels // step).T
        grid = np.full(
            ((cam.height + step - 1) // step, (cam.width + step - 1) // step), -1, "i4"
        )
        grid[gy, gx] = np.arange(len(points))
        a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
        faces = np.concatenate(
            [np.stack(tri, axis=-1).reshape(-1, 3) for tri in ((a, c, b), (b, c, d))]
        )
        faces = faces[(faces >= 0).all(1)]
        depths = z[faces]
        faces = faces[np.ptp(depths, axis=1) < np.maximum(0.07, 0.05 * depths.min(1))]
        if not len(faces):
            continue
        texcoords = (uv + 0.5) / [cam.width, cam.height]
        texcoords[:, 1] = 1.0 - texcoords[:, 1]  # trimesh's OpenGL texture convention
        material = trimesh.visual.material.PBRMaterial(
            name=name,
            baseColorTexture=image,
            baseColorFactor=[255, 255, 255, 255],
            metallicFactor=0.0,
            roughnessFactor=1.0,
            doubleSided=True,
        )
        mesh = trimesh.Trimesh(
            vertices=points,
            faces=faces,
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=texcoords, material=material),
        )
        scene.add_geometry(mesh, geom_name=name, node_name=name)
        counts[name] = {"faces": len(faces), "texture_size": list(image.size)}

    def unlit(tree):
        tree["extensionsUsed"] = ["KHR_materials_unlit"]
        for material in tree["materials"]:
            material["extensions"] = {"KHR_materials_unlit": {}}

    glb = trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=unlit)
    (OUT / "warehouse.glb").write_bytes(glb)
    loaded = trimesh.load(OUT / "warehouse.glb", force="scene", process=False)
    if sum(len(g.faces) for g in loaded.geometry.values()) != sum(
        v["faces"] for v in counts.values()
    ):
        raise ValueError("Mesh export lost faces")
    write_json(OUT / "mesh.json", counts)
    print("textured mesh", counts, flush=True)


if __name__ == "__main__":
    export()
