# Wider camera motion (branch `joohyung/wider-motion`)

The submitted Shared Latent Panorama holds up only for a small camera move: about
±15° of yaw and 1–2 m backward before empty pixels appear. This branch widens
that range without changing the submitted result. With no canvas file, the
pipeline still reproduces `candidates/ghibli-tea-valley/world.npz` array for
array. This was checked three times on the KCLOUD A100D-20C.

## What changed

1. **Motion envelope** (`submission/motion_envelope.py`). The script sweeps
   yaw, backward, lateral and forward motion from the generating camera on its
   own and renders each stop with the submission's gsplat renderer. It records
   the hole fraction (the complement of the benchmark's `alpha >= .8` coverage).
   The envelope of an axis is the largest amplitude, in both directions, that
   stays under a hole threshold.
2. **N × M synchronized crops** (`tiles`, `tile_px` in a `--canvas` JSON). The
   two-crop MultiDiffusion loop now takes any grid of SDXL crops, so the canvas
   can grow without changing the denoiser.
3. **Soft per-pixel strength** (`far_strength`, `far_ramp_px`). On a wider
   canvas, the reflected and blurred guide is a poor starting point far from
   the anchor: constant strength 0.84 left flat colour blocks and mirror
   streaks. The start step now ramps with distance outside the anchor, in the
   style of Differential Diffusion, so far pixels start from pure noise.
4. **Cylindrical canvas** (`"projection": "cylinder"`). On a pinhole canvas,
   vertical extent shrinks toward the sides. Even a 2432 px canvas therefore
   opened holes in the far corners at 20° of yaw. On the cylinder, every column
   has the same vertical extent:
   - the anchor is resampled onto a cylinder with the same focal length;
   - depth is read as horizontal distance (`r = z / cos θ`);
   - splat footprints use each column's tangent.

   Lifting a pixel and projecting it back gives an error of 3e-5 px.

Canvas files are in `submission/inputs/canvas/`:

| file | canvas | crops | note |
|---|---|---|---|
| `cyl-2x1-soft.json` | 1792 × 768 cylinder | 2 × (1152 × 768) | same compute as the submission, ±84° of azimuth |
| `cyl-3x1-tall-soft.json` | 2048 × 1024 cylinder | 3 × (1024 × 1024) | adds vertical extent for backward motion; peak 17.4 GiB |
| `wide-3x1-soft.json`, `wide-3x2-soft.json` | pinhole | 3 × 1 / 3 × 2 | superseded by the cylinder |

```bash
python synchronized_scene.py --input inputs/unified-scene.json --scene ghibli-tea-valley \
  --sdxl models/SDXL --depth models/DA2-small --output runs/cyltall-tea \
  --canvas inputs/canvas/cyl-3x1-tall-soft.json
python motion_envelope.py --world tea=runs/cyltall-tea/world.npz --output runs/envelope
```

## Motion envelope

Each cell is the largest move with at most 1% hole pixels at 960 × 540 and 80°
horizontal FOV. Yaw is in degrees and the other axes are in metres. Yaw was
swept in 5° steps up to 40°, then at 50° and 60°.

| scene | canvas | yaw | backward | lateral | forward |
|---|---|---|---|---|---|
| Tea Terraces | submitted | 15 | 2 | 2 | 2 |
| | cylinder 1792 × 768 | **40** | 2 | 4 | 8 |
| | tall cylinder 2048 × 1024 | **50** | **5** | 2 | 8 |
| Indigo Lane | submitted | 15 | 1 | 1 | 1 |
| | cylinder 1792 × 768 | **40** | 1 | 0 | 1 |
| | tall cylinder 2048 × 1024 | **50** | **3** | 1 | 2 |
| Alpine Pasture | submitted | 15 | 2 | 4 | 3 |
| | cylinder 1792 × 768 | **40** | 2 | 2 | 1 |
| | tall cylinder 2048 × 1024 | **50** | **4** | 2 | 0 |

- **Yaw.** Rotation does not depend on depth, so the yaw gain does not depend
  on the depth scale. On all three scenes it is free of holes up to the listed
  angle.
- **Backward.** Backward motion needs vertical extent. The holes open first at
  the ground below the original frustum.
- **Lateral and forward.** These are bounded by disocclusion behind nearby
  objects, which a single RGB-D layer cannot fill. They do not improve, and on
  Pasture they get worse, because the new canvas places different near
  geometry at the sides.

## Wide tour

`submission/inputs/wide-tour.json` is a 15 s route. It starts 2–4 m behind the
generating camera, yaws to ±35° and sways up to 1.2 m sideways (0.4 m in the
narrow lane), then moves forward. Coverage is the share of supported pixels
per frame:

| scene | submitted, mean / worst frame | cylinder 1792 × 768 | tall cylinder 2048 × 1024 |
|---|---|---|---|
| Tea Terraces | 83.1% / 51.8% | 98.8% / 95.5% | 98.0% / 83.1% |
| Indigo Lane | 88.3% / 63.4% | 98.9% / 97.0% | 99.6% / 98.4% |
| Alpine Pasture | 88.1% / 63.5% | 98.3% / 91.8% | 98.7% / 94.7% |

The animations below show, left to right, the submitted world, the 1792 × 768
cylinder and the 2048 × 1024 cylinder:

![Tea Terraces wide tour](media/wider-motion/tour-compare-tea.webp)
![Indigo Lane wide tour](media/wider-motion/tour-compare-indigo.webp)
![Alpine Pasture wide tour](media/wider-motion/tour-compare-pasture.webp)

## Known weaknesses

- The generated region far from the anchor can still turn flat: the right edge
  of the tall Tea canvas and the bottom-left corners. It shows only past about
  60° of yaw or at the lowest rows.
- On the tall Pasture canvas, the anchor boundary shows as a vertical
  light/dark band on the left.
- Near objects (a stone wall in Tea, a tree in Pasture) stretch when the
  camera moves sideways past them. Thin cracks open behind roof edges and
  along the ground on long forward moves.
- The next step is to render the moved pose, inpaint its holes with SDXL and
  lift a second layer. That fills lateral disocclusion, which a wider canvas
  cannot.
