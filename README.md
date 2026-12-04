# SceneGen

**Wider camera motion in prompt-generated 3D scenes**

KAIST AIC313 / CS378 CreativeGen, Fall 2026

[Wider-motion demo](docs/media/wider-motion/wide-compare-tea.mp4) · [Evaluation and figures](docs/results.md) · [Reproduce on KCLOUD](submission/README.md#reproduce-on-kcloud) · [Verified submission archive](submission/CreativeGen-source-data.zip)

![Tea Terraces viewed from the wider camera route](docs/media/scenegen/tea-wider-tour-frame.jpg)

## Abstract

Prompt-generated Gaussian scenes can look coherent near their initial camera and still develop holes, stretched surfaces, or an apparent zoom when the camera moves. SceneGen expands the usable camera range with a cylindrical shared-latent panorama, shape-preserving depth correction, and a Gaussian background layer for disocclusions. Across three team-authored scenes, the yaw envelope at a 1% hole threshold increases from **±15° to ±50°**. Forward travel grows from **1–3 m to 10–12 m** on the tested axes. The deepest stretches in Tea Terraces shrink from **7.1× to 1.6×** when the depth correction preserves local surface shape. We also report a FastGen configuration for each canvas. The wider-motion quality reference uses 30 shared updates. [Metrics and matched camera paths](docs/results.md)

## Contribution

We evaluate camera mobility and geometry together. The motion envelope measures how far the camera can translate or rotate while retaining pixel support. A fixed-RGB depth control measures how much the remapping stretches the scene. Matched turns and forward renders show how those effects appear in individual scenes.

The system combines established techniques for coupled diffusion, spatially varying edit strength, panoramic lifting, and disocclusion repair. The project contribution is their camera-aware integration and evaluation for translating and rotating through outdoor scenes on a single 20 GB vGPU. [MultiDiffusion](https://arxiv.org/abs/2302.08113) · [SyncTweedies](https://arxiv.org/abs/2403.14370) · [Differential Diffusion](https://arxiv.org/abs/2306.00950) · [DreamScene360](https://arxiv.org/abs/2404.06903) · [LucidDreamer](https://arxiv.org/abs/2311.13384)

## Building the original baseline

The independent-view comparison generates and lifts the side views separately. We adapted LucidDreamer’s alignment for their overlaps by projecting matched landmarks onto camera rays and interpolating depth corrections before repairing the overlap color. Roof lines and colors could still disagree when crossing a join. The flat baseline uses two overlapping crops on one 1,792 × 768 latent canvas. It first assembles the panorama, then estimates and calibrates depth on the anchor overlap, and lifts the RGB-D result once into a shared Gaussian field. [LucidDreamer alignment](https://arxiv.org/html/2311.13384#S3.SS1) · [Pinned upstream code](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484) · [Team alignment implementation](submission/align_lucid_scene_depth.py)

In the fixed-geometry Tea Terraces control, synchronized updates lowered final overlap latent MAE from **0.11657 to 0.00454** and the rendered RGB jump at the old seam probes from **9.55 to 8.77**. The camera, noise, and Gaussian geometry were held fixed. The wider-motion study starts with that synchronized baseline and targets the remaining holes and depth distortions exposed by larger camera moves. [Controlled ablation and matched renders](submission/comparison/tea-terraces/README.md)

## Model workflow

![Six SceneGen stages with actual Tea Terraces outputs for the anchor, cylindrical guide, shared panorama, corrected depth, disocclusion fill, and final tour](docs/media/scenegen/workflow.png)

1. **Generate the anchor.** SDXL Base 1.0 produces a front-facing image from the team's prompt and seed. The wider presets reproject the anchor at its fixed focal length onto a 2,048 × 1,024 cylinder and protect its central region. [SDXL](https://arxiv.org/abs/2307.01952) · [Scene inputs](submission/inputs/unified-scene.json)
2. **Denoise a shared panorama.** Three overlapping 1,024 × 1,024 views read the same latent and noise. Cosine blending combines their clean predictions before each Euler update. Edit strength increases with distance outside the anchor, and the protected latent is restored after each update. [Shared sampler](submission/synchronized_scene.py) · [Wider presets](submission/inputs/canvas)
3. **Correct depth and lift a Gaussian field.** Depth Anything V2 estimates anchor and panorama depth. The median depth ratio on their valid overlap sets the panorama scale. A bilateral decomposition of log depth preserves local relief while remapping the coarse surface, and depth-edge snapping limits stretched silhouettes. We then lift the RGB-D panorama into Gaussians. [Depth Anything V2](https://arxiv.org/abs/2406.09414) · [Depth correction](submission/src/reconstruction/far_depth.py) · [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
4. **Repair disocclusions and render.** Unsupported pixels at prescribed cameras define a mask for SDXL Base. Depth from the resulting fill aligns to valid depth around the mask, and the new Gaussians go into a persistent background layer. The six-panel figure uses the recorded Tea Terraces run. At the illustrated turning pose, the hole fraction falls from 13.55% to 0.00%. [Fill implementation](submission/fill_disocclusion.py) · [Figure provenance](docs/media/scenegen/figure-sources.json)

## Wider motion and shape preservation

We sweep one axis at a time from the anchor camera and report the last tested stop before unsupported pixels exceed 1%. A pixel is supported when its alpha is at least 0.8 and its rendered depth is valid. Yaw and lateral movement must pass in both directions. We render at 960 × 540 with an 80° horizontal field of view. The forward sweep ends at 12 m. [Measurement implementation](submission/motion_envelope.py) · [Original sweeps and controls](docs/wider-motion.md#이동-범위)

| Scene | Yaw | Backward | Lateral | Forward | Worst coverage on the wide tour |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tea Terraces | ±15° → ±50° | 2 → 6 m | 2 → 5 m | 2 → ≥12 m | 51.8% → 98.77% |
| Indigo Lane | ±15° → ±50° | 1 → 4 m | 1 → 6 m | 1 → ≥12 m | 63.4% → 99.95% |
| Alpine Pasture | ±15° → ±50° | 2 → 4 m | 4 → 6 m | 3 → 10 m | 63.5% → 99.51% |

![Axis-wise motion, worst-frame coverage, and geometry-only depth stretch](docs/media/wider-motion/motion-and-geometry.png)

The stretch control holds the panorama RGB and corresponding pixels fixed. The reported upper-decile depth-axis stretch changes from **7.1× to 1.6×** for Tea Terraces, **1.8× to 1.6×** for Indigo Lane, and **3.1× to 1.9×** for Alpine Pasture when the shape-preserving correction replaces the initial disparity shift. Top-down splat views expose the stretched foreground in the initial correction. At 8 m forward, the fixed-camera rendering also shows why a pixel-coverage score alone can favor a blurred view. [Top-down geometry](docs/media/scenegen/tea-depth-shape.jpg) · [Same-camera renderings at 8 m](docs/media/scenegen/tea-at-eight-meters.jpg)

The flat and cylindrical pipelines generate different content beyond the anchor. The measured envelope describes pixel support on the sampled axes. The stretch diagnostic measures relative deformation within a generated scene. The results describe three authored scenes with fixed seeds and static geometry. [Recorded camera and scene data](submission/experiments/fast_gen/results/wider-motion/summary.json)

## FastGen

The two representative accelerations use the same Tea Terraces anchor and their respective canvas camera paths. Times and depth errors below average the three evaluation scenes.

| Canvas and representative | Panorama U-Net calls | Timing | Depth fidelity |
| --- | ---: | --- | --- |
| Original flat canvas, 25 → 12 Euler Karras steps | 50 → 24 | Anchor and panorama **15.07 → 12.13 s**. Matched measured stages **35.34 → 32.83 s** | **3.54%** return-camera AbsRel against the 19-step render. **3/3** satisfy the 5% benchmark |
| Wider cylindrical canvas, 30 → 6 endpoint-distilled steps | 90 → 18 | Anchor and panorama **20.83 → 13.45 s**. World generation and disocclusion repair **174.50 → 149.71 s** | **25.15%** front-view AbsRel against the 30-step render, which remains the wider quality reference |

![Representative Tea Terraces frames from the original 12-step and wider six-step courses](docs/media/scenegen/fastgen-scenes.jpg)

The original timing adds the matched panorama, DA2 and lift, and 97-frame render stages. The wider time includes disocclusion repair, whose work varies with the resulting geometry. The wider LoRA uses latent endpoint MSE and multiscale RGB supervision against team-generated 30-step trajectories. The training split has 32 inputs and the development split has eight. The three showcase scenes define the fixed evaluation set. [Original-canvas graph](docs/media/wider-motion/flat-fastgen.png) · [Wider-canvas measurements](submission/experiments/fast_gen/results/wider-motion/summary.json) · [Training inputs](submission/experiments/fast_gen/distillation_inputs.json)

[Original 12-step tour](submission/experiments/fast_gen/results/error-roi/demo/ghibli-tea-valley/karras12-forward.mp4) · [Wider six-step tour](docs/media/wider-motion/tea-terraces-distilled6-wide.mp4) · [Full FastGen research log](submission/experiments/fast_gen/RESEARCH.md)

![Per-scene times for the 12-step flat and six-step wider runs](docs/media/scenegen/fastgen-timing.png)

<details>
<summary>Additional FastGen evidence</summary>

**Original canvas.** The staged comparison shows timing, forward calls, and return-view depth for the submitted 25 steps, Karras 12, and the learned six-step crop.

![The original-canvas sampling study](docs/media/wider-motion/flat-fastgen.png)

**Wider canvas.** The plots compare untrained Karras, a transferred masked Euler adapter, and the 30-step endpoint-distilled adapter. The same 30-step scene supplies the reference for their RGB and depth errors.

![Wider-motion fidelity](submission/experiments/fast_gen/results/wider-motion/fidelity.png)
![Wider-motion timing and coverage](submission/experiments/fast_gen/results/wider-motion/coverage-and-speed.png)

**LCM comparison.** The team LCM-LoRA reached 16.64 dB mean editable-region PSNR and 44.55% mean front-view depth AbsRel in the three-scene study. The render and training records preserve this comparison alongside the chosen Euler endpoint student. [LCM comparison figures](submission/experiments/fast_gen/results/wider-motion/lcm/fidelity.png) · [Ablation record](submission/experiments/fast_gen/RESEARCH.md#wider-motion-lcm-lora-재현)

</details>

## Experiments and reproduction

Use the [KCLOUD setup](submission/README.md#reproduce-on-kcloud) to install dependencies and verify SDXL Base 1.0 and Depth Anything V2 Metric Outdoor Small. From the `submission` directory, run the 30-step wider pipeline for all three scenes.

```bash
work="$(mktemp -d)"
python experiments/fast_gen/replay_wider_motion.py \
  --sdxl models/SDXL --depth models/DA2-small \
  --case native --output "$work/wider"
```

Each scene writes a generated anchor, guide, panorama, depth visualization, Gaussian world, disocclusion contact sheet, two rendered tours, and its motion-envelope measurements. The wide tour has 361 frames and the forward tour has 313 frames. The three showcase scenes use anchor seed `483112` and panorama seed `483123`. The fixed original-canvas checks reproduced nine anchor, panorama, and world records and 18 videos byte-for-byte on KCLOUD. [Reproduction checks](submission/experiments/fast_gen/results/reproduction/after-wider-merge.json) · [Accelerated run commands](submission/experiments/fast_gen/README.md#kcloud-재현) · [Figure regeneration](docs/results.md#피겨-재생성)

The verified ZIP captures the `submission/final` experiment snapshot, including prompts, camera paths, team weights, comparisons, and model provenance. The [experiment record](submission/experiments/fast_gen/RESEARCH.md) includes additional controls and failed candidates. The [original matched-camera study](submission/README.md#tea-terraces-ablations) preserves the independent and synchronized baselines and the fixed-geometry Tea Terraces controls.

## Models, software, and data

Generation and repair use the same pinned SDXL Base 1.0 checkpoint through Diffusers. Depth estimation uses Depth Anything V2 Metric Outdoor Small, and rendering uses gsplat. The inputs are team-authored prompts, seeds, and camera settings. The FastGen adapters and teacher targets were produced by the team using the permitted base model. Codex assisted with implementation, prompt brainstorming, and English documentation drafts. [Model revisions and checksums](submission/models.py) · [Diffusers](https://github.com/huggingface/diffusers/tree/v0.36.0) · [gsplat](https://github.com/nerfstudio-project/gsplat) · [CreativeGen rules](https://generative-models.kaist.ac.kr/creativegen/#important-notes)
