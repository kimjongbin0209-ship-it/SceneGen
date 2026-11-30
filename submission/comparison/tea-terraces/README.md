# Tea Terraces controlled ablations

Both paired videos use the existing 12.04-second showcase path with 289 identical camera poses at 24 fps. The right panel is the shared reference in both cases. [Denoising-only video](denoising.mp4) · [Depth-alignment-only video](depth-alignment.mp4) · [Matched stills at 3.25, 8.75 and 11.5 s](matched-views.jpg)

| Intervention | Measurement | Control | Shared |
| --- | --- | ---: | ---: |
| Denoising with fixed Gaussian geometry | Final overlap clean-latent MAE | 0.11657 | 0.00454 |
| Denoising with fixed Gaussian geometry | RGB jump at old seam probes | 9.55 | 8.77 |
| Denoising with fixed Gaussian geometry | RGB MAE from the anchor in its editable side rim | 28.45 | 28.51 |
| Depth scale fit with fixed RGB and raw depth | RGB jump at old seam probes | 8.97 | 8.77 |
| Depth scale fit with fixed RGB and raw depth | Mean absolute relative depth error on held-out anchor pixels | 8.481% | 8.653% |
| Depth scale fit with fixed RGB and raw depth | Mean tour coverage | 99.629% | 99.623% |

**Denoising.** Both variants use the exact same anchor, guide, tile windows, prompts, noise and Euler schedule. The control evolves the two windows separately and blends their final latents before the single VAE decode. The synchronized variant shares a canvas update at every step. The Gaussian positions, covariance and opacities are identical, so the rendered geometry and 99.623% coverage match at every tour pose. The synchronized RGB is pixel-identical to the archived Tea Terraces panorama. Its final crop disagreement is 96.1% lower. The editable source rim has nearly the same RGB error against the original anchor in both variants.

**Depth scale.** Both variants use the same panorama, the same pair of Depth Anything V2 predictions, the same camera intrinsics and the same source colors. The control independently fits scales of 1.2180 and 1.1837 in the two windows and blends them across the overlap. The shared fit uses one scale of 1.1935. Calibration uses 248,811 valid anchor pixels and checks agreement against the anchor depth estimator on 82,937 withheld pixels. The reported relative error is an agreement measure against the estimator. The common-support mean absolute change in rendered depth is 0.105 m along the tour.

The seam diagnostic pools 576 common-support pixel pairs at 3.25 and 8.75 s, with positions selected from the archived independent-world geometry. The near pose at 11.5 s has zero such pairs. The original benchmark camera stops give the same ordering over 1,123 pairs. The archived independent world scores 15.64 there, followed by 8.19 for the fixed-geometry independent RGB, 7.70 for per-window depth and 7.29 for the shared reference. These are separate one-factor effects on the shared reference. [Per-frame measurements and controls](measurements.json) · [Frozen probe coordinates and scores](seam-probes.json)

## Reproduce on KCLOUD

From the submission root, use the existing [CUDA setup](../../README.md#reproduce-on-kcloud). The frozen RGB anchor is provided here. The two scripts recreate the controlled fields and paired videos, and the third replays the published seam probes.

```sh
run="$(mktemp -d)"
python ablate_panorama.py --input inputs/unified-scene.json \
  --scene ghibli-tea-valley --sdxl models/SDXL --depth models/DA2-small \
  --anchor comparison/tea-terraces/reference-anchor.png --output "$run/worlds"
python render_ablation_tours.py --input inputs/unified-scene.json \
  --tour-record evidence/unified/ghibli-tea-valley-forward-tour.json \
  --worlds "$run/worlds" --output "$run/videos"
python audit_ablation_seams.py --input inputs/unified-scene.json \
  --tour-record evidence/unified/ghibli-tea-valley-forward-tour.json \
  --worlds "$run/worlds" --pairs-from comparison/tea-terraces/seam-probes.json \
  --output "$run/videos/replayed-seams.json"
```
