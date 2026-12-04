# SceneGen

**Wider camera motion in prompt-generated 3D scenes**

KAIST AIC313 / CS378 CreativeGen, Fall 2026

| Tea Terraces | Indigo Lane |
| :---: | :---: |
| [![Animated Tea Terraces camera tour](docs/media/scenegen/tours/ghibli-tea-valley.webp)](docs/media/scenegen/tours/ghibli-tea-valley.mp4?raw=true) | [![Animated Indigo Lane camera tour](docs/media/scenegen/tours/anime-indigo-lane.webp)](docs/media/scenegen/tours/anime-indigo-lane.mp4?raw=true) |
| Ghibli-inspired painted terraces · [Play the original MP4](docs/media/scenegen/tours/ghibli-tea-valley.mp4?raw=true) | Japanese anime-style village · [Play the original MP4](docs/media/scenegen/tours/anime-indigo-lane.mp4?raw=true) |

Both tours render the persistent Gaussians along the recorded 361-frame camera route using the 30-step wider configuration. [Video and figure provenance](docs/media/scenegen/figure-sources.json)

[Wider workflow](#wider-pipeline) · [Camera envelope and geometry](#wider-motion-and-shape-preservation) · [FastGen](#fastgen) · [Reproduce on KCLOUD](submission/README.md#reproduce-on-kcloud) · [Verified submission archive](submission/CreativeGen-source-data.zip)

## Abstract

Prompt-generated Gaussian scenes can look coherent near their initial camera and still develop holes, stretched surfaces, or an apparent zoom when the camera moves. SceneGen expands the usable camera range with a cylindrical shared-latent panorama, shape-preserving depth correction, and a Gaussian background layer for disocclusions. Across three team-authored scenes, the yaw envelope at a 1% hole threshold increases from **±15° to ±50°**. Forward travel grows from **1–3 m to 10–12 m** on the tested axes. The deepest stretches in Tea Terraces shrink from **7.1× to 1.6×** when the depth correction preserves local surface shape. We also report a FastGen configuration for each canvas. The wider-motion quality reference uses 30 shared updates. [Metrics and matched camera paths](docs/results.md)

## Contribution

We evaluate camera mobility and geometry together. The motion envelope measures how far the camera can translate or rotate while retaining pixel support. A fixed-RGB depth control measures how much the remapping stretches the scene. Matched turns and forward renders show how those effects appear in individual scenes.

The system combines established techniques for coupled diffusion, spatially varying edit strength, panoramic lifting, and disocclusion repair. The project contribution is their camera-aware integration and evaluation for translating and rotating through outdoor scenes on a single 20 GB vGPU. [MultiDiffusion](https://arxiv.org/abs/2302.08113) · [SyncTweedies](https://arxiv.org/abs/2403.14370) · [Differential Diffusion](https://arxiv.org/abs/2306.00950) · [DreamScene360](https://arxiv.org/abs/2404.06903) · [LucidDreamer](https://arxiv.org/abs/2311.13384)

## Wider pipeline

![SceneGen shared model workflow with the Tea Terraces anchor, panorama, calibrated depth, camera paths in the Gaussian field, output renders, and Baseline, Wider, and FastGen branches](docs/media/scenegen/wider-scene-overview.png)

*Figure 1. SceneGen uses a common SDXL anchor and branches into the flat and wider canvases. The detailed wider path shows the recorded Tea Terraces panorama, depth, and repair. The numbered inset marks camera poses on sampled centers from the final Gaussian scene. The four output panels render that same field at two turns and two forward positions. The lower branches mark the two representative FastGen schedules in purple and show the evaluated flat six-step variant.* [Figure sources and camera poses](docs/media/scenegen/figure-sources.json)

<details>
<summary>Detailed sampler, depth, and background update graph</summary>

![Wider model diagram showing three SDXL crops fused into one Euler step, anchor-calibrated DA2 depth, shape correction, Gaussian backprojection, and a repeated background fill loop](docs/media/scenegen/wider-workflow.png)

</details>

**Synchronized panorama.** SDXL Base 1.0 produces the anchor from a team prompt and seed. We warp it at the fixed focal length onto a 2,048 × 1,024 cylinder. The VAE encodes a reflected and softened guide into the canvas latent. The three 1,024 × 1,024 crops overlap by 512 px with their neighbors. At each timestep, the frozen U-Net predicts a clean latent for each crop, and the sampler takes one Euler step with their cosine-weighted fusion.

$$
\widehat{z}_0(x) = \sum_{j:\,x\in C_j} w_j(x)\,\widehat{z}_{0,j}(x),
\qquad \sum_{j:\,x\in C_j} w_j(x) = 1.
$$

The edit strength rises from 0.84 to 1.0 as the distance outside the anchor increases across the 32–160 px ramp. Each step restores the noised guide in the protected core and in pixels whose edit step has yet to start. One decode and an anchor-core blend produce the RGB panorama. [SDXL](https://arxiv.org/abs/2307.01952) · [Shared sampler](submission/synchronized_scene.py) · [Canvas presets](submission/inputs/canvas)

**Calibrated depth and Gaussian lift.** DA2 predicts anchor and panorama depth. We convert the reprojected anchor depth into cylindrical radial distance, $r_a=z_a/\cos\theta$, and use the median ratio $r_a/z_p$ on valid overlap to set the panorama scale. After snapping depth edges, a bilateral filter estimates the coarse log-depth surface $b=B(\ell)$ for $\ell=\log r$. We remap it with a capped-slope disparity-derived function $\phi$ and add back the original local relief.

$$
\ell' = \phi(b) + (\ell-b).
$$

At each valid pixel, we backproject the panorama color and corrected depth along the corresponding cylindrical ray to build the foreground Gaussians. [Depth Anything V2](https://arxiv.org/abs/2406.09414) · [Depth correction](submission/src/reconstruction/far_depth.py) · [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

**Disocclusion repair.** For each prescribed camera, gsplat renders the foreground and accumulated background. Pixels with alpha below 0.8 or depth at most 0.1 m are unsupported. When they cover at least 0.3% of the image, we dilate their mask by 4 px and fill it with the SDXL Base components. DA2 estimates fill depth and we fit its median gain on supported pixels around the mask. We lift masked pixels into the background and carry the updated field to the next pose. At the illustrated Tea Terraces pose, the unsupported fraction falls from 13.55% to 0.00%. [Repair implementation](submission/fill_disocclusion.py) · [Intermediate-output contact sheet](docs/media/scenegen/workflow.png) · [Figure provenance](docs/media/scenegen/figure-sources.json)

## Building the original baseline

The independent-view comparison generates and lifts the side views separately. We adapted LucidDreamer’s alignment for their overlaps by projecting matched landmarks onto camera rays and interpolating depth corrections before repairing the overlap color. Roof lines and colors could still disagree when crossing a join. The flat baseline uses two 1,152 × 768 crops with a 512 px overlap on a 1,792 × 768 canvas. It first assembles the panorama, then estimates and calibrates depth on the anchor overlap, and lifts the RGB-D result once into a shared Gaussian field. [LucidDreamer alignment](https://arxiv.org/html/2311.13384#S3.SS1) · [Pinned upstream code](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484) · [Team alignment implementation](submission/align_lucid_scene_depth.py)

![History of the baseline comparing separate image lifts and LucidDreamer overlap correction with one synchronized flat panorama and Gaussian lift](docs/media/scenegen/baseline-workflow.png)

In the fixed-geometry Tea Terraces control, synchronized updates lowered final overlap latent MAE from **0.11657 to 0.00454** and the rendered RGB jump at the old seam probes from **9.55 to 8.77**. The camera, noise, and Gaussian geometry were held fixed. The wider-motion study starts with that synchronized baseline and targets the remaining holes and depth distortions exposed by larger camera moves. [Controlled ablation and matched renders](submission/comparison/tea-terraces/README.md)

## Wider motion and shape preservation

We sweep one axis at a time from the anchor camera and report the last tested stop before unsupported pixels exceed 1%. A pixel is supported when its alpha is at least 0.8 and its rendered depth is valid. Yaw and lateral movement must pass in both directions. We render at 960 × 540 with an 80° horizontal field of view. The forward sweep ends at 12 m. [Measurement implementation](submission/motion_envelope.py) · [Original sweeps and controls](docs/wider-motion.md#이동-범위)

| Scene | Yaw | Backward | Lateral | Forward | Worst coverage on the wide tour |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tea Terraces | ±15° → ±50° | 2 → 6 m | 2 → 5 m | 2 → ≥12 m | 51.8% → 98.77% |
| Indigo Lane | ±15° → ±50° | 1 → 4 m | 1 → 6 m | 1 → ≥12 m | 63.4% → 99.95% |
| Alpine Pasture | ±15° → ±50° | 2 → 4 m | 4 → 6 m | 3 → 10 m | 63.5% → 99.51% |

![Axis-wise motion, worst-frame coverage, and geometry-only depth stretch](docs/media/wider-motion/motion-and-geometry.png)

### Staged Tea Terraces comparison

The two-tile cylinder extends yaw at the original 1,792 × 768 resolution. The three-tile canvas extends yaw further, while filling disocclusions brings the lateral envelope from 2 m to 5 m. The last row combines dense lifting, final depth correction, and the full fill schedule. [Staged measurements](docs/wider-motion.md#이동-범위)

| Configuration | Yaw | Backward | Lateral | Forward |
| --- | ---: | ---: | ---: | ---: |
| Submitted flat canvas | ±15° | 2 m | 2 m | 2 m |
| Two-tile cylinder | ±40° | 2 m | 4 m | 8 m |
| Three-tile cylinder | ±50° | 5 m | 2 m | 8 m |
| Three-tile cylinder with stride-two fill | ±50° | 6 m | 5 m | 8 m |
| Final shape-preserving wider configuration | ±50° | 6 m | 5 m | ≥12 m |

The forward value for the stride-two fill comes from a separate diagnostic run. The fixed-RGB control below isolates the depth-remapping change. [Wider study records](docs/wider-motion.md#이동-범위)

The stretch control holds the panorama RGB and corresponding pixels fixed. The reported upper-decile depth-axis stretch changes from **7.1× to 1.6×** for Tea Terraces, **1.8× to 1.6×** for Indigo Lane, and **3.1× to 1.9×** for Alpine Pasture when the shape-preserving correction replaces the initial disparity shift. Top-down splat views expose the stretched foreground in the initial correction. At 8 m forward, the fixed-camera rendering also shows why a pixel-coverage score alone can favor a blurred view. [Top-down geometry](docs/media/scenegen/tea-depth-shape.jpg) · [Same-camera renderings at 8 m](docs/media/scenegen/tea-at-eight-meters.jpg)

The flat and cylindrical pipelines generate different content beyond the anchor. The measured envelope describes pixel support on the sampled axes. The stretch diagnostic measures relative deformation within a generated scene. The results describe three authored scenes with fixed seeds and static geometry. [Recorded camera and scene data](submission/experiments/fast_gen/results/wider-motion/summary.json)

## FastGen

The representative flat accelerator changes only the shared Euler Karras schedule. The wider accelerator distills the 30-step endpoint into a six-step rank-four LoRA student with the same conditioning and initial noise. The fitting uses masked latent MSE and a multiscale RGB term. Inference loads the resulting adapter and runs the existing wider reconstruction and repair stages. [Training implementation](submission/experiments/fast_gen/train_wider_six.py) · [Evaluation record](submission/experiments/fast_gen/results/wider-motion/summary.json)

![FastGen routes comparing flat Karras sampling with offline wider LoRA distillation and six-step inference](docs/media/scenegen/fastgen-workflow.png)

### FastGen demos

| Tea Terraces · Flat 12 | Alpine Pasture · Flat 6 | Tea Terraces · Wider 6 |
| :---: | :---: | :---: |
| [![Tea Terraces · Flat 12 camera tour](docs/media/scenegen/tours/tea-flat12.webp)](submission/experiments/fast_gen/results/error-roi/demo/ghibli-tea-valley/karras12-forward.mp4?raw=true) | [![Alpine Pasture · Flat 6 camera tour](docs/media/scenegen/tours/alpine-flat6.webp)](submission/experiments/fast_gen/results/error-roi/demo/meadow/selected-forward.mp4?raw=true) | [![Tea Terraces · Wider 6 camera tour](docs/media/scenegen/tours/tea-wider6.webp)](docs/media/scenegen/tours/tea-wider-masked6.mp4?raw=true) |
| Euler Karras · [Play MP4](submission/experiments/fast_gen/results/error-roi/demo/ghibli-tea-valley/karras12-forward.mp4?raw=true) | Euler LoRA + learned crop · [Play MP4](submission/experiments/fast_gen/results/error-roi/demo/meadow/selected-forward.mp4?raw=true) | Transferred masked Euler LoRA · [Play MP4](docs/media/scenegen/tours/tea-wider-masked6.mp4?raw=true) |

The two flat clips show the Karras and learned-crop schedules. The wider clip uses transferred masked Euler LoRA. It has the highest editable-region PSNR among the recorded wider six-step cases (**26.12 dB**). The 30-step wider tours above remain the quality reference. [Clip provenance](docs/media/scenegen/figure-sources.json)

### Representative results

Across the three flat scenes, 12-step Karras averages **30.95 dB** editable-region PSNR against the 19-step panorama. The tested six-step Euler LoRA with learned crop averages **27.11 dB**. [Three-scene comparison](submission/experiments/fast_gen/results/error-roi/demo/summary.json)

The two illustrated tours share the Tea Terraces anchor and use their canvas-specific camera paths. Times and depth errors below average the three evaluation scenes.

| Canvas and representative | Panorama U-Net calls | Timing | Depth fidelity |
| --- | ---: | --- | --- |
| Original flat canvas, 25 → 12 Euler Karras steps | 50 → 24 | Anchor and panorama **15.07 → 12.13 s**. Matched measured stages **35.34 → 32.83 s** | **30.95 dB** editable-region PSNR against the 19-step panorama |
| Wider cylindrical canvas, 30 → 6 endpoint-distilled steps | 90 → 18 | Anchor and panorama **20.83 → 13.45 s**. World generation and disocclusion repair **174.50 → 149.71 s** | **22.81 dB** editable-region PSNR against the 30-step panorama |

![Representative Tea Terraces frames from the original 12-step and wider six-step courses](docs/media/scenegen/fastgen-scenes.jpg)

The original timing adds the matched panorama, DA2 and lift, and 97-frame render stages. The wider time includes disocclusion repair, whose work varies with the resulting geometry. The training split has 32 inputs and the development split has eight. The three showcase scenes define the fixed evaluation set. [Original-canvas graph](docs/media/wider-motion/flat-fastgen.png) · [Wider-canvas measurements](submission/experiments/fast_gen/results/wider-motion/summary.json) · [Training inputs](submission/experiments/fast_gen/distillation_inputs.json)

[Full FastGen research log](submission/experiments/fast_gen/RESEARCH.md)

![Per-scene times for the 12-step flat and six-step wider runs](docs/media/scenegen/fastgen-timing.png)

<details>
<summary>Additional FastGen evidence</summary>

**Original canvas.** The archived comparison contains stage timings, call counts, and camera measurements for the submitted 25 steps, Karras 12, and the learned six-step crop. [Run and render records](submission/experiments/fast_gen/results/error-roi/demo/summary.json)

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
