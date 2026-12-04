# Consistent Text-to-3D Scenes from a Shared Latent Panorama

KAIST CreativeGen project studying where to enforce view consistency in text-generated Gaussian scenes. A single 20 GB KCLOUD vGPU generates and renders the two village showcases and the photorealistic pasture comparison.

[한국어](README.ko.md) · [Source and data ZIP](submission/CreativeGen-source-data.zip) · [Packaging guide](submission/README.md#source-and-data-package) · [Reproduction](submission/README.md#reproduce-on-kcloud) · [FastGen results](submission/experiments/fast_gen/README.md) · [Wider-motion demos](docs/wider-motion.md)

**The principal result is a wider camera envelope.** Across three scenes, supported yaw increased from ±15° to ±50°. The FastGen study shows the original canvas at 12 steps and the wider canvas at six steps. [Range, shape preservation, and FastGen](docs/results.md)

## Representative 12-second tours

| Tea Terraces at Golden Hour | An Evening on Indigo Lane |
| --- | --- |
| [![Tea Terraces tour showing the farmhouse and tea slopes as the camera advances](docs/media/tea-terraces-tour.webp)](submission/candidates/ghibli-tea-valley/tour.mp4?raw=true) | [![Indigo Lane tour showing both rows of eaves as the camera moves down the street](docs/media/indigo-lane-tour.webp)](submission/candidates/anime-indigo-lane/tour.mp4?raw=true) |
| [Full MP4](submission/candidates/ghibli-tea-valley/tour.mp4?raw=true) · [SuperSplat PLY](submission/candidates/ghibli-tea-valley/scene.ply) | [Full MP4](submission/candidates/anime-indigo-lane/tour.mp4?raw=true) · [SuperSplat PLY](submission/candidates/anime-indigo-lane/scene.ply) |

Both tours advance into the scene while sweeping left and right. The terrace scene uses gouache and watercolor, and the lane uses crisp cel-shaded eaves and walls. [Showcase files](submission/candidates/README.md) · [Pasture comparison](submission/comparison/meadow/comparison.mp4)

## Research question

Do nearby views stay more consistent if their extensions share an image state during denoising and enter 3D at a common depth scale? We compare a pipeline that does this with independent outpainting followed by depth and color alignment. The three scenes use matched camera poses for the comparison. The record includes a case where a real wall edge makes a seam metric rise. [Settings and measured results](submission/evidence/unified/selection.json)

The method builds on existing work in overlapping diffusion crops and panoramic Gaussian scene generation. Our study evaluates these ideas in a short-range, anchor-preserving setting and traces a disagreement between the fixed-coordinate metric and the rendered scene. The matched benchmark measures the combined pipeline. The controlled Tea Terraces study then varies crop coupling and depth calibration separately. A visibility-aware evaluation could track the same surfaces as the camera moves. [MultiDiffusion](https://arxiv.org/abs/2302.08113) · [SyncTweedies](https://arxiv.org/abs/2403.14370) · [DreamScene360](https://arxiv.org/abs/2404.06903)

## Model architecture

![Model architecture showing the anchor, shared two-crop denoising loop, anchor-calibrated depth and Gaussian outputs](submission/figures/unified/model-overview.png)

SDXL Base creates an anchor and expands it with two crops that overlap by 512 pixels. The crop estimates jointly update a shared latent, with the anchor core protected at every step. Depth Anything V2 estimates anchor and wide depth. Their median ratio on the protected region sets one scale for the panorama, which is backprojected into a Gaussian scene. [Pipeline source](submission/synchronized_scene.py) · [Prompts and configuration](submission/inputs/unified-scene.json)

## Worked example from Tea Terraces

![Actual Tea Terraces SDXL anchor, overlapping guide, synchronized panorama, calibrated depth, frontal Gaussian render and rightward tour render](submission/figures/unified/ghibli-tea-valley/workflow-detail.jpg)

The example traces one run from its SDXL anchor through the edited canvas and metric depth to front and side views rendered from one saved field. [Detailed workflow](submission/README.md#tea-terraces-workflow)

## Matched-camera results

![Identical front, left and right benchmark cameras for Tea Terraces, Indigo Lane and Alpine Pasture](submission/figures/unified/three-scenes.jpg)

| Scene | Coverage, independent → shared | RGB difference at old joins |
| --- | ---: | ---: |
| Tea Terraces | 99.718% → 99.948% | 15.64 → 7.30 |
| Indigo Lane | 99.767% → 99.839% | 30.32 → 34.86 |
| Alpine Pasture | 99.919% → 99.999% | 19.18 → 4.99 |

The coverage values use the common 97-frame path. The RGB score uses fixed pixel pairs spanning the original joins. During the Indigo Lane right turn, the original coordinates cross a cream wall and a dark post in the new render, which raises the pooled score. [Annotated result](submission/figures/unified/anime-indigo-lane/join-diagnostic.jpg) · [Per-view measurements](submission/evidence/unified/indigo-lane-join-diagnostic.json)

## Controlled Tea Terraces comparisons

Both pairs use the same 289 camera poses. The fixed-geometry comparison reduces the old-seam RGB jump from 9.55 to 8.77 with shared denoising. The fixed-RGB comparison changes it from 8.97 to 8.77 with a shared depth scale, while held-out depth error increases slightly. [Denoising video](submission/comparison/tea-terraces/denoising.mp4) · [Depth-alignment video](submission/comparison/tea-terraces/depth-alignment.mp4) · [Measurements and controls](submission/comparison/tea-terraces/README.md)

## Reproduce on KCLOUD

Start with the prompts and pinned checkpoints in the submission guide. The unified entry point recreates both village scenes and the pasture comparison. Recorded synchronized generation peaked at 16.21 GiB. [Environment and commands](submission/README.md#reproduce-on-kcloud)
