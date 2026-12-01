# Consistent Text-to-3D Scenes from a Shared Latent Panorama

**Tea Terraces at Golden Hour** and **An Evening on Indigo Lane** are the representative results. Both were made with the same SDXL and Depth Anything V2 checkpoints, seeds, mask widths and Gaussian renderer. Each tour lasts about 12 seconds and sweeps left and right while advancing into the scene. The PLY opens directly in SuperSplat. [NeurIPS write-up draft](writeup-draft.pdf) · [LaTeX source](writeup-draft.tex)

## Representative results

| Scene | 12-second tour | SuperSplat | Gaussian world | Matched benchmark |
| --- | --- | --- | --- | --- |
| Tea Terraces at Golden Hour | [MP4](candidates/ghibli-tea-valley/tour.mp4) | [PLY](candidates/ghibli-tea-valley/scene.ply) | [NPZ](candidates/ghibli-tea-valley/world.npz) | [MP4](candidates/ghibli-tea-valley/comparison.mp4) |
| An Evening on Indigo Lane | [MP4](candidates/anime-indigo-lane/tour.mp4) | [PLY](candidates/anime-indigo-lane/scene.ply) | [NPZ](candidates/anime-indigo-lane/world.npz) | [MP4](candidates/anime-indigo-lane/comparison.mp4) |

[Scene and workflow guide](candidates/README.md) · [Tour keyframes](inputs/candidate-tour.json)

## Photorealistic comparison

**Alpine Pasture at Golden Hour** tests the same pipeline on grazing animals and grassy slopes. The benchmark comparison videos use the same 97 poses at 12 fps across all three scenes. The independent-view baseline is shown on the left and the synchronized result on the right. [Pasture matched comparison](comparison/meadow/comparison.mp4) · [Pasture tour](comparison/meadow/tour.mp4) · [Pasture PLY](comparison/meadow/scene.ply) · [Pasture NPZ](comparison/meadow/world.npz)

## Research question and comparison

We study whether enforcing agreement during image generation improves short lateral tours of prompt-generated scenes. The independent baseline outpaints separately, aligns depth using a LucidDreamer-style camera-ray correction, and repairs overlap color. The other pipeline shares the SDXL crop updates and lifts one anchor-calibrated panorama. The matched-camera comparison measures both pipelines end to end.

The project records a failure mode of fixed seam coordinates in addition to the benchmark scores. A natural edge can enter the sampled region after generation and increase the score. A controlled Tea Terraces study varies crop synchronization with the lift fixed, then varies depth alignment with RGB and raw depth fixed. [LucidDreamer](https://arxiv.org/abs/2311.13384) · [MultiDiffusion](https://arxiv.org/abs/2302.08113) · [SyncTweedies](https://arxiv.org/abs/2403.14370) · [DreamScene360](https://arxiv.org/abs/2404.06903)

## Model architecture

![Anchor generation, synchronized outpainting, depth calibration and Gaussian scene rendering](figures/unified/model-overview.png)

## Tea Terraces workflow

![The Tea Terraces workflow follows the actual SDXL anchor, masked guide, RGB panorama, calibrated depth, Gaussian render and rightward tour view](figures/unified/ghibli-tea-valley/workflow-detail.jpg)

1. **Text to anchor.** The scene text starts with “Wide eye-level panorama of a small Japanese tea farming hamlet.” The second positive prompt specifies gouache and transparent watercolor over graphite. Both negative prompts constrain unwanted structures and visual artifacts, including detached roofs and a broken bridge. SDXL Base renders a 1,024 × 576 anchor at seed 483112 with 33 denoising steps and guidance 6.1. [Full positive, negative and extension prompts](inputs/unified-scene.json)
2. **Anchor to editable guide.** Center the anchor on a 1,792 × 768 canvas. Reflect and soften the colors outside it, then release a 92-pixel rim within the original image for outpainting. The dashed box shows the protected core. The VAE encodes one canvas. The left window covers image columns 0–1151 and the right one covers 640–1791, giving a 512-pixel overlap.
3. **Shared guide to RGB panorama.** The two windows use the same latent state, noise field, and scene-extension text, including the instruction to carry the stream and terrace contours across the crop edge. At each Karras Euler step they predict clean latents, and complementary cosine weights fuse the overlap into one scheduler update. Restore the appropriately noised anchor in the protected core at every step. Use seed 483123, guidance 5.45, strength 0.84, and 25 effective steps from the 30-step schedule. Decode with the VAE and blend the original anchor along its rim. In Tea Terraces, the mean difference between the two crop predictions in the overlap decreases from 0.2433 at the first step to 0.00454 at the last step. [KCLOUD run record](evidence/unified/ghibli-tea-valley.json)
4. **RGB to calibrated depth.** Depth Anything V2 Metric Outdoor Small estimates depth for the anchor and the whole decoded panorama. Match the corresponding pixels in the protected core and take the median ratio of valid anchor depth to raw panorama depth. The scale for Tea Terraces is 1.1944. Multiply the wide depth by this ratio and clamp it to 0.38–108 metres.
5. **Depth to Gaussian field.** Keep the anchor focal length and center the principal point in the larger panorama. Backproject the RGB and calibrated depth at a two-pixel stride into 344,064 Gaussians. Their centers come from the camera rays, colors from the panorama, and covariances from neighboring depth-derived tangents plus a small thickness. Suppress tangent depth changes across large local discontinuities to limit stretched splats.
6. **Field to tour and PLY.** The frontal render and the lateral frame at 8.75 s come from the same saved field. Move the camera forward and sweep left and right for the 12-second tour. Export the splats as a SuperSplat PLY and the tour as an MP4. [Tea Terraces tour](candidates/ghibli-tea-valley/tour.mp4) · [SuperSplat PLY](candidates/ghibli-tea-valley/scene.ply) · [Camera keyframes](inputs/candidate-tour.json)

## Matched-camera benchmark


| Scene | Mean coverage, independent → synchronized | Mean 8-bit RGB difference at the old joins |
| --- | ---: | ---: |
| Tea Terraces | 99.718% → 99.948% | 15.64 → 7.30 |
| Indigo Lane | 99.767% → 99.839% | 30.32 → 34.86 |
| Alpine Pasture | 99.919% → 99.999% | 19.18 → 4.99 |

Coverage uses all 97 frames on the shared benchmark route. The RGB difference samples fixed pixel pairs along the baseline joins at the left turn, right turn and retreat. At the Indigo Lane right turn (5.00 s), a screen region containing 72 pairs spans a white wall and dark timber post in the new render. Those pairs add 5.69 points to the pooled change and the other 1,250 pairs contribute −1.15 points. The original score includes all 1,322 pairs. [Three-scene gallery](figures/unified/three-scenes.jpg) · [Measurements](evidence/unified/selection.json) · [Measured right-turn pixels](figures/unified/anime-indigo-lane/join-diagnostic.jpg) · [Per-view diagnosis](evidence/unified/indigo-lane-join-diagnostic.json)

The matched-camera study comprised five independent builds and four synchronized builds, including the smaller Tea Terraces pilot. We showcase Tea Terraces for the continuity of its roofs, hillside terraces and mountain silhouette during lateral movement. Indigo Lane adds a cel-shaded scene with sharp roof and wall edges. Alpine Pasture supplies the photorealistic comparison. All three final synchronized builds use anchor seed 483112, panorama seed 483123 and a 512-pixel overlap. Their sampled peak was 16.21 GiB on one 20 GB KCLOUD GRID A100D-20C. [Prompts, pose and repair seeds](inputs/unified-scene.json) · [Earlier prompt trials](evidence/unified/prompt-trials.json)

## Controlled Tea Terraces comparisons

The paired videos follow the same existing 12.04-second tour. With fixed geometry, synchronized denoising reduces final overlap latent MAE from 0.11657 to 0.00454 and the old-seam RGB jump from 9.55 to 8.77. With fixed RGB and raw depth, the shared scale gives a smaller RGB-jump reduction from 8.97 to 8.77 and slightly higher error against the held-out anchor depth estimates. [Denoising-only video](comparison/tea-terraces/denoising.mp4) · [Depth-alignment-only video](comparison/tea-terraces/depth-alignment.mp4) · [Controls, metrics and commands](comparison/tea-terraces/README.md)

## Reproduce on KCLOUD

Unpack the source and data archive and enter the `CreativeGen` directory. Use Linux, Python 3.12, one 20 GB CUDA vGPU, the CUDA 12.4 toolkit, a C++ toolchain and FFmpeg with libx264. The checkpoint helper downloads and verifies SDXL Base 1.0 and Depth Anything V2 Metric Outdoor Small.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python models.py models --download
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src
work="$(mktemp -d)"
config=inputs/unified-scene.json
sdxl=models/SDXL
depth=models/DA2-small
```

### Synchronized scenes and forward tours

The shared run generates the scenes from their prompts and seeds. It saves each panorama, depth image, `world.npz`, `scene.ply`, `viewer.html` and 97-frame benchmark tour in its scene directory. The scene flags below put the three rows in report order. The forward tour command uses the generated world and the included keyframes to render 289 frames at 24 fps.

```sh
python run_unified_scene.py --input "$config" --sdxl "$sdxl" --depth "$depth" \
  --scene ghibli-tea-valley --scene anime-indigo-lane --scene meadow \
  --output "$work/shared"

for scene in ghibli-tea-valley anime-indigo-lane meadow; do
  python render_candidate_tour.py --input inputs/candidate-tour.json --scene "$scene" \
    --world "$work/shared/$scene/world.npz" --output "$work/forward/$scene"
done
```

Open a generated viewer in a WebGL 2 browser or import the PLY in SuperSplat. [SuperSplat editor](https://superspl.at/editor)

### Independent comparison and Indigo Lane audit

The independent mode generates separate side views, aligns their depth and repairs overlap using the same prompts and recorded seeds. Pass each independent world to the synchronized entry point to measure both worlds along the 97-pose route. Sample support and the seam pixel counts and RGB means are recorded in `report.json`.

```sh
python run_unified_scene.py --mode independent --input "$config" \
  --sdxl "$sdxl" --depth "$depth" --output "$work/independent"

for scene in ghibli-tea-valley anime-indigo-lane meadow; do
  baseline="$work/independent/$scene/final"
  matched="$work/matched/$scene"
  python synchronized_scene.py --input "$config" --scene "$scene" \
    --sdxl "$sdxl" --depth "$depth" --baseline "$baseline/world.npz" --output "$matched"
  ffmpeg -v error -i "$baseline/tour.mp4" -i "$matched/tour.mp4" \
    -filter_complex hstack=shortest=1 -an -c:v libx264 -crf 18 \
    -pix_fmt yuv420p "$matched/comparison.mp4"
done

scene=anime-indigo-lane
matched="$work/matched/$scene"
python audit_join_metric.py --input "$config" --record "$matched/report.json" \
  --before "$work/independent/$scene/final/world.npz" --after "$matched/world.npz" \
  --output "$work/indigo-lane-audit"
```

For Table 1, average `alpha_before` and `alpha_after` across the frames, and weight the seam RGB means by the number of sampled pixel pairs. The Indigo Lane script checks both world hashes and writes the annotated diagnostic, per-view results and sample arrays.

The archive includes the three independent worlds used in the published comparison. Their SHA-256 hashes are in `evidence/unified/selection.json`. For the published benchmark with regenerated synchronized worlds, use `comparison/baselines/$scene/world.npz` as `--baseline`. For the published Indigo Lane diagnostic, render the actual saved pair using the original run record.

```sh
python audit_join_metric.py --input "$config" --record evidence/unified/anime-indigo-lane.json \
  --before comparison/baselines/anime-indigo-lane/world.npz \
  --after candidates/anime-indigo-lane/world.npz --output "$work/indigo-lane-published-audit"
```

### Tea Terraces ablations

Use the generated Tea Terraces anchor and the archived 289-pose camera record. The released anchor is a cached output of the same SDXL run. Its hash is recorded in `evidence/unified/ghibli-tea-valley.json`. The frozen probes reproduce the comparisons at the published pixel pairs.

```sh
scene=ghibli-tea-valley
study="$work/tea-terraces-ablation"
tour_record="evidence/unified/$scene-forward-tour.json"
python ablate_panorama.py --input "$config" --scene "$scene" --sdxl "$sdxl" --depth "$depth" \
  --anchor "$work/shared/$scene/anchor.png" --output "$study/worlds"
python render_ablation_tours.py --input "$config" --tour-record "$tour_record" \
  --worlds "$study/worlds" --output "$study/videos"
python audit_ablation_seams.py --input "$config" --tour-record "$tour_record" \
  --worlds "$study/worlds" --pairs-from comparison/tea-terraces/seam-probes.json \
  --output "$study/videos/replayed-seams.json"
```

Use `measurements.json` and `replayed-seams.json` in the study video directory for Table 2. To derive the probe coordinates from a fresh independent world, replace `--pairs-from comparison/tea-terraces/seam-probes.json` with `--baseline "$work/independent/ghibli-tea-valley/final/world.npz"`.

### Write-up figures

- **Figure 1.** The source archive includes the architecture schematic.
- **Figure 2.** Arrange `anchor.png`, `inpaint-guide.png`, `panorama.png` and `panorama-depth.png` from the Tea Terraces shared run, followed by `front.jpg` and the frame at 8.75 s from its forward tour. Place `anchor-depth.png` as the depth inset. Annotate the guide with the two windows at columns 0–1151 and 640–1791 and the protected core inside the 92-pixel anchor rim.
- **Figure 3.** The three-scene shared run writes `three-scenes.jpg` at the output root.
- **Figure 4.** Take frame 78 (3.25 s) of `denoising.mp4` and `depth-alignment.mp4` for the top and bottom rows. Remove each 48-pixel title bar, resize the pair to 960 × 270, and keep the full width and rows 59–227. Add the condition labels above each panel.

## Sources

- **Model weights.** SDXL Base 1.0 generates the RGB images. Depth Anything V2 Metric Outdoor Small estimates the depth of the generated anchor and novel views. The model helper pins checkpoint revisions and verifies file hashes. [SDXL paper](https://arxiv.org/abs/2307.01952) · [SDXL Base weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Depth Anything V2 paper](https://arxiv.org/abs/2406.09414) · [Metric Outdoor Small weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf)
- **Method references.** Overlapping diffusion crops and shared clean estimates draw on MultiDiffusion and SyncTweedies. The independent baseline uses the cited LucidDreamer camera-ray correction. [MultiDiffusion code](https://github.com/omerbt/MultiDiffusion/blob/master/panorama.py) · [SyncTweedies code](https://github.com/KAIST-Visual-AI-Group/SyncTweedies) · [LucidDreamer code and attribution](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L427-L487)
- **Implementation dependencies.** Diffusers and Transformers run the models. gsplat performs CUDA rasterization and FFmpeg encodes the rendered frames. [Diffusers 0.36.0](https://github.com/huggingface/diffusers/tree/v0.36.0) · [Transformers 4.57.3](https://github.com/huggingface/transformers/tree/v4.57.3) · [gsplat paper](https://jmlr.org/papers/v26/24-1476.html) · [gsplat 1.5.3](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3) · [FFmpeg](https://ffmpeg.org/)

## Write-up

The draft uses the included NeurIPS 2026 preprint style on A4. Run `latexmk -pdf writeup-draft.tex`. Replace the team and student placeholders before saving the final file as `Team_{TEAM ID}_writeup.pdf`. [NeurIPS template](https://neurips.cc/Conferences/2026/CallForPapers) · [CreativeGen submission instructions](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit)
