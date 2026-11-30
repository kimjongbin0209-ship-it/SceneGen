# Consistent Text-to-3D Scenes from a Shared Latent Panorama

**Tea Terraces at Golden Hour** and **An Evening on Indigo Lane** are the representative results. Both were made with the same SDXL and Depth Anything V2 checkpoints, seeds, mask widths and Gaussian renderer. Each tour lasts about 12 seconds and sweeps left and right while advancing into the scene. The PLY opens directly in SuperSplat. [NeurIPS write-up draft](writeup-draft.pdf) · [LaTeX source](writeup-draft.tex) · [Submission ZIP](CreativeGen-source-data.zip)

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

The study includes five independent builds and four synchronized builds. Final runs use anchor seed 483112, panorama seed 483123 and a 512-pixel overlap. They peaked at 16.21 GiB on a single 20 GB KCLOUD GRID A100D-20C. [Complete positive and negative prompts](inputs/unified-scene.json) · [Earlier prompt trials](evidence/unified/prompt-trials.json)

## Controlled Tea Terraces comparisons

The paired videos follow the same existing 12.04-second tour. With fixed geometry, synchronized denoising reduces final overlap latent MAE from 0.11657 to 0.00454 and the old-seam RGB jump from 9.55 to 8.77. With fixed RGB and raw depth, the shared scale gives a smaller RGB-jump reduction from 8.97 to 8.77 and slightly higher error against the held-out anchor depth estimates. [Denoising-only video](comparison/tea-terraces/denoising.mp4) · [Depth-alignment-only video](comparison/tea-terraces/depth-alignment.mp4) · [Controls, metrics and commands](comparison/tea-terraces/README.md)

## Reproduce on KCLOUD

Use Linux, Python 3.12, one 20 GB CUDA vGPU, a CUDA 12.4 toolkit, a C++ toolchain and FFmpeg. From this directory, install the recorded dependencies and download the pinned checkpoints. The command generates both representative villages and outputs the panorama, depth, Gaussian world, MP4, browser viewer and SuperSplat PLY.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install diffusers==0.36.0 transformers==4.57.3 huggingface-hub==0.36.0
python models.py models --download --with-village
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src
run="$(mktemp -d)"
python run_unified_scene.py --input inputs/unified-scene.json \
  --scene ghibli-tea-valley --scene anime-indigo-lane \
  --sdxl models/SDXL --depth models/DA2-small --output "$run"
```

Use `--scene meadow` on its own to generate the pasture comparison. Omit the scene flags to generate all three. To recreate the independent benchmark, run the same command with `--mode independent` and a fresh output directory. For the matched comparison, pass its `<scene>/final/world.npz` as `--baseline` to `synchronized_scene.py` with the corresponding `--scene`, `--input`, model paths and another fresh output directory. Use FFmpeg's `hstack=shortest=1` filter with the independent tour as the first input and the synchronized tour as the second. The provided `audit_join_metric.py` uses the Indigo Lane sample pairs and checks the recorded world hashes.

Open the generated `<scene>/viewer.html` with a WebGL 2 browser or import one of the bundled PLY files directly in SuperSplat. [SuperSplat editor](https://superspl.at/editor)

To render a forward tour from a bundled world on KCLOUD, run the following command after setting up the CUDA environment above. The route keyframes control the approach, both lateral turns and the final forward view.

```sh
scene=ghibli-tea-valley
python render_candidate_tour.py --input inputs/candidate-tour.json --scene "$scene" \
  --world "candidates/$scene/world.npz" --output "$(mktemp -d)"
```

## Write-up

The draft uses the NeurIPS 2026 preprint template on A4. Put the official `neurips_2026.sty` next to the source and run `latexmk -pdf writeup-draft.tex`. Replace the team and student placeholders before saving the final file as `Team_{TEAM ID}_writeup.pdf`. [NeurIPS template](https://neurips.cc/Conferences/2026/CallForPapers) · [CreativeGen submission instructions](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit)

[Earlier experiment records](EXPERIMENTS.md)
