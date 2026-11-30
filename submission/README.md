# Consistent Text-to-3D Scenes from a Shared Latent Panorama

The selected project scene is **Tea Terraces at Golden Hour**. All three candidates use one prompt-to-3D entry point. The positive and negative prompts define the scene. Model checkpoints, seeds, sampler, mask widths and the camera path are shared. [Selected tour](assets/unified-final-tour.mp4) · [Matched comparison video](assets/unified-final-paired-tour.mp4) · [Gaussian world](assets/unified-final-world.npz) · [Write-up draft](writeup-draft.pdf) · [Prompt-to-3D workflow](figures/unified/selected/workflow.jpg)

## Synchronized generation

Separate SDXL outpaintings can extend the same mountain or roof in different directions. The previous independent-view baseline uses paired depth registration, LucidDreamer ray alignment and depth-gated overlap RGB repair. Its remaining side panels motivated a shared canvas during generation. In the final pipeline, two overlapping crops predict the clean latent at each Euler step. A cosine weighted average makes both crops commit to one update where they overlap. The new model inputs are the text prompts and the anchor produced by our SDXL Base run. The completed panorama gets one Depth Anything V2 Metric Outdoor Small depth map before one Gaussian lift. [MultiDiffusion sampling reference](https://github.com/omerbt/MultiDiffusion/blob/master/panorama.py) · [SyncTweedies reference](https://github.com/KAIST-Visual-AI-Group/SyncTweedies) · [SyncDiffusion paper](https://arxiv.org/abs/2306.05178) · [LucidDreamer depth reference](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L427-L487)

| Candidate | Mean coverage, independent → synchronized | Mean 8-bit RGB difference at the old joins |
| --- | ---: | ---: |
| Alpine pasture | 99.919% → 99.999% | 19.18 → 4.99 |
| Tea terraces | 99.718% → 99.948% | 15.64 → 7.30 |
| Japanese animation village | 99.767% → 99.839% | 30.32 → 34.86 |

Coverage uses all 97 frames on the identical route. RGB difference uses fixed sampled pairs around each baseline's nested seams, at the left, right and retreat stops. The pairs can cross genuine new feature boundaries, so we compare the actual renders as well. The tea village has the clearest continuity from its roofs and terraces to the distant ridge. The pasture preserves its grass slope and cabins, with residual blur at some edges. The Japanese lane's high-contrast roof and wall edges are still visible at some turns. [Three candidates](figures/unified/three-scenes.jpg) · [Decision and measurements](evidence/unified/selection.json)

The study includes five independent builds and four synchronized builds. The final three synchronized runs use anchor seed 483112 and panorama seed 483123 with the same 512-pixel overlap. We retain the first pasture and lane texts as recorded trials. The final synchronized runs peaked at 16.21 GiB on one 20 GB KCLOUD GRID A100D-20C. [Common settings and prompts](inputs/unified-scene.json) · [Earlier prompt trials](evidence/unified/prompt-trials.json)

## Run the selected project on KCLOUD

From this directory, install the project dependencies and prepare the two model checkpoints. The command writes the panorama and its depth map, the Gaussian world, the MP4, a local browser viewer and a PLY suitable for SuperSplat.

```sh
python -m pip install -r requirements.txt
python -m pip install diffusers==0.36.0 transformers==4.57.3 huggingface-hub==0.36.0
python models.py models --download --with-village
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src
run="$(mktemp -d)"
python run_unified_scene.py --input inputs/unified-scene.json \
  --scene ghibli-tea-valley --sdxl models/SDXL --depth models/DA2-small --output "$run"
```

Omit `--scene` to render all three with the same settings. The `--mode independent` flag reproduces the independent-view benchmark. Pass that run's `final/world.npz` to `synchronized_scene.py --baseline` with the corresponding `--scene` and common inputs to recreate the aligned comparison frames and join scores. The browser viewer and PLY for each local replay are in `replay/unified/<scene>/`.


## Earlier experiments and saved baselines

The submission shows a static Alpine pasture with two grazing cows and a timber cabin, alongside a watercolor village. Both scenes use a shared multi-view RGB-D refinement pass. The 12-second pasture route starts behind the original view, passes both sides, and returns to its starting pose.

- Pasture · [Walkthrough](assets/meadow-multiview-tour.mp4) · [Gaussian world](assets/meadow-multiview-world.npz) · [Camera comparison](figures/meadow-multiview.png)
- Village · [Walkthrough](assets/village-multiview-tour.mp4) · [Gaussian world](assets/village-multiview-world.npz) · [Camera comparison](figures/village-multiview.png)
- [Report draft](writeup-draft.pdf)

## Open the scene

Open `replay/meadow/multiview-viewer.html` or `replay/village/multiview-viewer.html` in a WebGL 2 browser. Drag to look, use WASD to move, or play the recorded route. **보강 전** and **보강 후** switch between the two worlds at the current pose. Use **지도 지점 이동** for the exact inspection cameras.

Export the saved worlds as PLYs with NumPy and SciPy installed, then import them into SuperSplat. The self-contained viewer preserves each saved world's primary and background ordering. [SuperSplat Editor](https://superspl.at/editor) · [Import guide](https://developer.playcanvas.com/user-manual/supersplat/editor/import-export/)

```sh
for scene in meadow village; do
  python export_splats.py "assets/$scene-multiview-world.npz" \
    "replay/$scene/multiview.ply" --include-background
done
```

## Shared multi-view geometry on KCLOUD

We render the saved world at six translated and rotated cameras per scene. A full-frame mask identifies connected low-opacity regions. The pasture adds masks near the cow silhouettes from the generated anchor. SDXL Base fills each edit with the visible neighborhood as context. DA2 Metric Outdoor Small estimates depth, and a robust scale and shift plus local ray correction align the new estimates with the saved scene. A sample must match RGB and depth in a second camera before entering the shared 3D cloud. Terrain proposals also require a connected edge that agrees with the prior in color and depth. The pasture moves 504 anchor splats along their original rays and removes 1,413 uncorroborated auxiliary samples around the animal contours. [Pasture prompts and poses](inputs/meadow-multiview.json) · [Village prompts and poses](inputs/village-multiview.json) · [LucidDreamer ray alignment](https://arxiv.org/html/2311.13384#S3.SS1)

We tested five sequential proposals per scene (351141–351145 and 351251–351255), and two sets of six paired proposals (351161–351166 and 351261–351266 in both runs). We selected the paired pass with the connected boundary check. The sequential pass produced detached fragments, while the intermediate paired pass retained scattered village edge samples and more auxiliary pasture splats. Both selected runs executed all SDXL and DA2 inference and 3D render comparisons on one KCLOUD GRID A100D-20C with gsplat 1.5.3. Peak sampled device use was 11.55 GiB.

| Matched CUDA measurement | Before | After |
| --- | ---: | ---: |
| Pasture disconnected silhouette pixels at left oblique view | 465 | 86 |
| Pasture disconnected silhouette pixels at right oblique view | 252 | 78 |
| Pasture mean support across 145 frames | 99.99% | 99.97% |
| Village mean support across 97 frames | 82.71% | 87.67% |
| Village mean area with alpha below 0.35 | 0.132% | 0.090% |

The pasture count measures pixels with alpha above 0.55 outside the largest component in each isolated cow-silhouette render. The shared cloud gained 161 corroborated cow splats. Both rear-position proposals were held because they lacked cross-view agreement. The full render still shows smeared hindquarters in the widest oblique views. The village gained 8,160 splats, with exposed margins at the widest inspection poses. The route support uses the same CUDA renderer for both worlds, counting pixels with alpha at least 0.8 and depth above 0.1 m. [Pasture CUDA record](evidence/explore/multiview.json) · [Village CUDA record](evidence/village/multiview.json)

Use the KCLOUD CUDA environment below. Install the exact inference libraries for this experiment after the base requirements and fetch or verify the pinned checkpoints. Use fresh output directories.

```sh
python -m pip install diffusers==0.36.0 transformers==4.57.3 huggingface-hub==0.36.0
python models.py models --download --with-village
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src

python complete_multiview.py --input inputs/meadow-multiview.json \
  --base assets/meadow-panorama-world.npz --route evidence/explore/world.json \
  --anchor-image figures/anchor.png --sdxl models/SDXL --depth models/DA2-small \
  --output replay/meadow-generated-multiview
python complete_multiview.py --input inputs/village-multiview.json \
  --base assets/village-world.npz --route inputs/village-route.json \
  --sdxl models/SDXL --depth models/DA2-small --output replay/village-generated-multiview
```

The exact starting worlds are shipped alongside the outputs. The earlier experiments below include the commands that generate those inputs from text. Each new run writes the world, MP4, comparison PNG, and a JSON record. Run these commands to reconstruct both interactive comparisons directly from the submitted worlds.

```sh
PYTHONPATH=src python export_multiview.py --input inputs/meadow-multiview.json \
  --base assets/meadow-panorama-world.npz --world assets/meadow-multiview-world.npz \
  --route evidence/explore/world.json --output replay/meadow/multiview-viewer.html
PYTHONPATH=src python export_multiview.py --input inputs/village-multiview.json \
  --base assets/village-world.npz --world assets/village-multiview-world.npz \
  --route inputs/village-route.json --output replay/village/multiview-viewer.html
```

## Pasture background registration on KCLOUD

This experiment starts at the exact pasture world archived in `b49433e`. Two translated cameras resample overlapping strips along the original field and hillside joins with SDXL Base. DA2 Metric Outdoor Small estimates each image's camera-z depth. We fit both depth maps against the same co-visible background points and penalize disagreement in world coordinates. We adapt LucidDreamer's camera-ray projection and linear interpolation of depth residuals, with nearest-neighbor fallback and depth-aware weighting near occlusions. The adapted routine inherits the upstream CC BY-NC-SA 4.0 license. [LucidDreamer source](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484) · [Upstream license](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/LICENSE)

Once the registered pixels agree in both depth and RGB, we reproject them into a common scene patch. SDXL fills the remaining hill strip at the shared camera. Its pixels undergo a separate depth check before updating the appearance of the saved surface. Both side views must verify a depth change before an existing Gaussian can move. The run updates the colors of 10,292 Gaussians and moves 6,508. The original pasture serves as the main submission replay, with this run available for direct comparison. [RGB-D workflow](figures/meadow-shared-depth-workflow.jpg) · [Prompts and poses](inputs/meadow-shared-depth.json)

| Matched measurement | Before | Shared depth |
| --- | ---: | ---: |
| Median 3D separation at 1,510 shared background points | 1.17 m | 0.22 m |
| 90th percentile separation at those points | 2.94 m | 2.19 m |
| Relative depth jump at the rendered join | 0.88% | 0.70% |
| Absolute 8-bit channel difference at the rendered join | 5.48 | 5.46 |
| Mean supported pixels over the 145 matched frames | 99.972% | 99.965% |

The first two rows compare raw DA2 depths with the final registration at spatially held-out correspondences on the restored scene. The rim rows average measurements from five fixed inspection views with a visible target seam. At each view we measure the median relative depth jump and mean absolute RGB jump on corresponding pixels supported in both renders. The strongest improvement is in geometric alignment. Some tree and hillside color differences remain at oblique views. Inference and rendering used one KCLOUD GRID A100D-20C. [Paired video, original on the left](assets/meadow-shared-depth-pair.mp4) · [Still comparison](figures/meadow-shared-depth-compare.jpg) · [Gaussian world](assets/meadow-shared-depth-world.npz) · [KCLOUD record](evidence/explore/shared-depth.json)

Open `replay/meadow/shared-depth-viewer.html` for camera control in WebGL 2 or open `replay/meadow/shared-depth.ply` in SuperSplat. Reproduce the experiment and the viewer from this directory.

```sh
run="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python meadow_shared_depth.py \
  --input inputs/meadow-shared-depth.json --base assets/meadow-multiview-world.npz \
  --route evidence/explore/world.json --subject-config inputs/meadow-multiview.json \
  --anchor-image figures/anchor.png --sdxl models/SDXL --depth models/DA2-small \
  --output "$run" --world "$run/world.npz"

PYTHONPATH=src python export_multiview.py --input inputs/meadow-multiview.json \
  --base assets/meadow-multiview-world.npz --world "$run/world.npz" \
  --route evidence/explore/world.json --output "$run/shared-depth-viewer.html"
python export_splats.py "$run/world.npz" "$run/shared-depth.ply" --include-background
```

## Hillside and tree color matching on KCLOUD

The baseline is the shared-depth pasture from `797ed23`. We replay its two SDXL captures with the archived seeds, then reproject their colors onto the same co-visible 3D surface. On the overlapping pixels we fit CIELAB luminance gains and offsets, align chroma, and interpolate the remaining offsets among nearby samples of similar depth. These matched colors guide SDXL inpainting in a 9,577-pixel mask along the hillside and tree joins. The final projection changes the RGB values of 5,552 visible Gaussians while keeping the saved depth, positions, covariance, and opacity fixed. [Prompts and settings](inputs/meadow-color-match.json) · [Color workflow](figures/meadow-color-match-workflow.jpg)

| Matched measurement | Before | After |
| --- | ---: | ---: |
| Mean absolute luminance difference, L* | 8.40 | 5.84 |
| Mean CIELAB color difference, ΔE76 | 11.91 | 8.67 |
| Mean 8-bit channel jump across the rendered join | 5.82 | 5.40 |

The first two rows use 451 co-visible samples withheld from the color fit. The last row averages the five fixed camera inspections used to select the repaint. We tested two SDXL inpaints and five repaint-and-blend settings. The selected strength is 0.50 with left and right blend weights of 0.22 and 0.90. Some oblique views retain a visible color break. All inference and rendering ran on one KCLOUD GRID A100D-20C. The paired video has the depth-aligned baseline on the left and the fixed-geometry color pass on the right, both at 145 poses and 12 fps. [Paired video](assets/meadow-color-match-pair.mp4) · [Matched stills](figures/meadow-color-match-compare.jpg) · [Run record](evidence/explore/color-match.json)

The local replay is `replay/meadow/color-match-viewer.html`. Its scene switch compares both sets of colors with the same camera. The updated world is available for export and regeneration. [Gaussian world](assets/meadow-color-match-world.npz)

```sh
run="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python meadow_color_match.py \
  --input inputs/meadow-color-match.json --base assets/meadow-shared-depth-world.npz \
  --source assets/meadow-multiview-world.npz --source-config inputs/meadow-shared-depth.json \
  --subject-config inputs/meadow-multiview.json --route evidence/explore/world.json \
  --anchor-image figures/anchor.png --sdxl models/SDXL --output "$run"

PYTHONPATH=src python export_multiview.py --input inputs/meadow-multiview.json \
  --base assets/meadow-shared-depth-world.npz --world "$run/world.npz" \
  --route evidence/explore/world.json --output "$run/color-match-viewer.html"
python export_splats.py "$run/world.npz" "$run/color-match.ply" --include-background
```

## Reprojection diagnostics and masked camera-ray repair

The three scene comparisons show the reprojected RGB, edit mask, exact SDXL guide, full SDXL decoder output, and composited RGB before geometry fusion. The first three rows use the saved scene at the left, right, and retreat stops of its original tour. The last row uses the anchor splats at the left stop to expose a wide unknown area. The decoder invents an extra head and dark sky fragments in the anchor-only pasture capture. All nine production composites preserve the existing RGB outside the edit. The local lossless bundle includes all 60 PNGs and the camera records at `replay/lucid/stage1-original-images.zip`.

- **Alpine Pasture** · [Reprojection and SDXL frames](figures/meadow-stage1.jpg) · [Matched 3D renders](figures/meadow-lucid-compare.jpg) · [Tour comparison](assets/meadow-lucid-pair.mp4)
- **Tea Terraces at Golden Hour** · [Reprojection and SDXL frames](figures/ghibli-tea-valley-stage1.jpg) · [Matched 3D renders](figures/ghibli-tea-valley-lucid-compare.jpg) · [Tour comparison](assets/ghibli-tea-valley-lucid-pair.mp4)
- **An Evening on Indigo Lane** · [Reprojection and SDXL frames](figures/anime-indigo-lane-stage1.jpg) · [Matched 3D renders](figures/anime-indigo-lane-lucid-compare.jpg) · [Tour comparison](assets/anime-indigo-lane-lucid-pair.mp4)

The revised pass matches visible Gaussian centers to the new monocular depth and fits one positive camera-z scale. At the actual edit boundary it projects the existing 3D points onto the generated rays and interpolates their depth corrections into the mask, holding zero correction at all four image corners. The installed patch moves eligible surface splats along the camera ray and tests their appearance and coverage from all three inspection stops. [LucidDreamer boundary implementation](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484)

| Scene | Mean 8-bit RGB jump across the inspected seams | Mean support on the full matched route | Repaints accepted |
| --- | ---: | ---: | ---: |
| Alpine Pasture | 5.81 → 5.05 | 99.97% → 99.97% | 3/3 |
| Tea Terraces at Golden Hour | 1.82 → 1.76 | 99.73% → 99.73% | 1/3 |
| An Evening on Indigo Lane | 1.86 → 1.86 | 99.69% → 99.69% | 0/3 |

The test accepts three pasture updates and one painted-valley update. The cel-shaded lane uses its expanded geometry and colors because its repaint candidates increased the measured RGB join. This preserves the distinct lane style and records where the inpainting step needs improvement.

Run these two stages on KCLOUD with the saved depth-aligned pasture. For either village, first run the earlier two-view build, then pass its `world.npz` and `report.json` as the base and route. Use the matching `inputs/<scene>-lucid.json`. Open `replay/lucid/<scene>-viewer.html` for each scene.

```sh
run="$(mktemp -d)"
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src
python lucid_capture.py --input inputs/meadow-lucid.json \
  --base assets/meadow-color-match-world.npz --sdxl models/SDXL --output "$run/captures"
python refine_lucid_joins.py --input inputs/meadow-lucid.json \
  --base assets/meadow-color-match-world.npz --capture "$run/captures" \
  --route evidence/explore/world.json --depth models/DA2-small --output "$run/repaired"
```

## Fixed-camera pasture mask experiment on KCLOUD

We start from the archived anchor-only pasture at pose \([0,-3.6,16.066]\). The three cases share a 960 × 544 image, point reprojection and identical first-pass SDXL seeds. We adapt LucidDreamer's linear projected-color interpolation and 9 × 9 / 11 × 11 support filters, using front-surface visibility for the saved Gaussian scene. Each case uses separate prompts and masks for the sky and for grass behind the cows. [LucidDreamer projection and mask code](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L383-L419) · [Inputs](inputs/meadow-lucid-mask-ablation.json)

The overlap case dilates both context masks by up to 34 px. The strict case excludes every original projected pixel. The two-stage case starts with that exact strict result and erases a narrow band within 12 px of the original/generated boundary before repainting. The sky and grass are seeded from the retained pixels on both sides of the band. All three final composites preserve 52,980 reprojected cow pixels. The split masks preserve the chosen anchor's surrounding scene outside the test regions.

| Mask policy | Projected pixels within the edit | Projected pixels changed | Mean RGB jump on the fixed join |
| --- | ---: | ---: | ---: |
| 34 px overlap | 64,374 | 63,861 | 12.51 |
| Strict no overlap | 0 | 0 | 43.16 |
| No overlap followed by a 12 px rim | 25,330 | 24,644 | 14.53 |

The last row describes the second pass applied to the strict result. RGB scores average the absolute 8-bit channel difference across 2,619 fixed pixel pairs. The second pass reduces the bright fringe visible with strict masking. A narrow light contour remains along parts of the Holstein. These results record the 2D inpainting stage. [Matched SDXL decoder outputs](figures/meadow-mask-ablation/sdxl-raw-comparison.jpg) · [Masks and protected composites](figures/meadow-mask-ablation/masks-and-composites.jpg) · [KCLOUD record](evidence/explore/meadow-mask-ablation.json)

The local lossless bundle is `replay/meadow-mask-ablation/meadow-mask-ablation-originals.zip`. To reproduce the inputs, run the reprojection diagnostic above and use its `captures/anchor-only` output.

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python meadow_lucid_mask_ablation.py \
  --input inputs/meadow-lucid-mask-ablation.json --base assets/meadow-color-match-world.npz \
  --anchor-image figures/anchor.png --subject-config inputs/meadow-multiview.json \
  --prior-capture "$run/captures/anchor-only" --sdxl models/SDXL --output "$run/mask-ablation"
```

## Pasture occlusion and skyline repair

At the original 960 × 544 left oblique camera `[0, -3.6, 16.066]`, the reprojection already shows pale fragments along both cows. The previous 12 px rim preserves some partially covered pixels as context. Its sky and grass masks do not rebuild the right mountain, which drops at the projection boundary.

We implement two ideas independently with the existing SDXL Base 1.0 pipeline. [3D Photography](https://arxiv.org/abs/2004.04727) separates foreground occlusions from farther scene layers. We remove cow rays when projecting the grass guide, transfer detail from the remaining grass projections, and derive their shading from the target view's surroundings. We inpaint the farther layer with the animals hidden, restore 41,164 high-confidence cow pixels from the anchor, then inpaint only the remaining portions of their outlines. [Official 3D Photography reference implementation](https://github.com/vt-vl-lab/3d-photo-inpainting/blob/master/mesh.py)

[EdgeConnect](https://arxiv.org/abs/1901.00212) completes the structure before generating RGB. We fit a cubic Hermite curve to the measured left skyline and the previous SDXL result at the far-right endpoint. We use this curve to align the sky and terrain guides, then repaint across both parts of the join. All visual inputs come from our own pipeline. The official repositories supplied methodological references. The experiment uses our implementation and the same allowed SDXL Base checkpoint. [Official EdgeConnect reference implementation](https://github.com/knazeri/edge-connect/blob/master/src/edge_connect.py) · [Course rules](https://generative-models.kaist.ac.kr/creativegen/)

| Matched image at the fixed camera | Right skyline jump | Blue-gray fringe pixels near the cows |
| --- | ---: | ---: |
| Previous narrow-rim composite | 37 px | 1,135 |
| Softer inpainting | 0 px | 62 |
| Selected balanced inpainting | 0 px | 18 |

The skyline jump compares the median detected sky-to-terrain crossing in columns 745–751 and 763–770. The fringe count detects the pale blue-gray matte tint in a fixed band around the disocclusions. This color metric measures the projection fringe. Cow anatomy and novel-view geometry need independent verification. The selected left hindquarters and some grass still have visible texture differences. This experiment ends at the 2D composite. [Full-frame comparison](figures/meadow-layered/before-after.jpg) · [Cow detail](figures/meadow-layered/cow-detail.jpg) · [Ridge detail](figures/meadow-layered/ridge-detail.jpg) · [Exact SDXL decoder stages](figures/meadow-layered/sdxl-decoder-stages.jpg) · [KCLOUD record](evidence/explore/meadow-layered-inpaint.json)

We tested eight candidates with 22 SDXL calls on one KCLOUD GRID A100D-20C. Trials 1–2 used shared cow-and-grass edits (cow and ridge seed pairs 483717/483807 and 483723/483819). Trials 3–4 separated grass, cow outlines, and ridge (seed triples 483851/483857/483807 and 483873/483879/483819). Trials 5–6 added brightness matching and a connected flank guide (483901/483911/483807 and 483927/483937/483819). Trials 7–8 restricted the grass edit further (483927/483937/483819 and 483952/483969/483807). We kept trial 6 by visual inspection of the coat boundary, grass texture and right skyline. Trial 6 had fewer visible grass seams than the narrower trials. Its re-run produced the selected composite and all three raw decoder PNGs byte for byte.

Run the existing reprojection and mask commands above, then reproduce the two retained candidates with the same generated scene and checkpoint.

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python meadow_layered_inpaint.py \
  --input inputs/meadow-layered-inpaint.json --base assets/meadow-color-match-world.npz \
  --anchor-image figures/anchor.png --subject-config inputs/meadow-multiview.json \
  --prior-capture "$run/captures/anchor-only" --mask-ablation "$run/mask-ablation" \
  --sdxl models/SDXL --output "$run/layered-inpaint"
```

## Two animated villages on KCLOUD

We generated an original gouache-and-watercolor tea village and a contemporary cel-shaded Japanese lane. Each input stores both SDXL encoders' detailed positive and negative prompts, seeds, and the prompts for extending the sides and repainting seams. The tea village uses ochre roofs, olive terraces and blue mountain layers. The animation lane pairs indigo tiles with coral paving, precise ink contours and two-tone shadows.

- **Tea Terraces at Golden Hour** · [Detailed prompts](inputs/ghibli-tea-valley.json) · [Tour](assets/ghibli-tea-valley-lucid-tour.mp4) · [Gaussian world](assets/ghibli-tea-valley-lucid-world.npz) · [Workflow](figures/ghibli-tea-valley-workflow.jpg) · [Inspection views](figures/ghibli-tea-valley-views.jpg) · [Run record](evidence/village/ghibli-tea-valley-build.json)
- **An Evening on Indigo Lane** · [Detailed prompts](inputs/anime-indigo-lane.json) · [Tour](assets/anime-indigo-lane-lucid-tour.mp4) · [Gaussian world](assets/anime-indigo-lane-lucid-world.npz) · [Workflow](figures/anime-indigo-lane-workflow.jpg) · [Inspection views](figures/anime-indigo-lane-views.jpg) · [Run record](evidence/village/anime-indigo-lane-build.json)

The pipeline starts with a single SDXL Base anchor and DA2 Metric Outdoor Small depth. Two translated and rotated cameras outpaint overlapping views. Shared background landmarks calibrate both depth maps, then LucidDreamer camera-ray residuals correct local differences. We fuse the co-visible color using robust luminance and chroma matching in CIELAB. Depth-checked inpainting fills newly visible turn gaps. A final narrow masked pass edits seam colors on the fixed Gaussian geometry. [LucidDreamer alignment source](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484)

| Scene | Mean route support, anchor → final | Held-out median 3D gap | Held-out mean ΔE76 |
| --- | ---: | ---: | ---: |
| Tea Terraces at Golden Hour | 87.46% → 99.73% | 2.87 → 0.05 m | 14.19 → 6.82 |
| An Evening on Indigo Lane | 88.52% → 99.69% | 0.56 → 0.10 m | 22.93 → 13.26 |

Both scenes use the same 97-pose, 960 × 540, 12 fps route. Support counts image rays with alpha at least 0.8 and depth above 0.1 m. Each depth and color metric uses its own held-out set of correspondences between the two generated views. The runs executed on one KCLOUD GRID A100D-20C. Large rotations can expose the edge of the reconstructed scene.

Open `replay/lucid/ghibli-tea-valley-viewer.html` or `replay/lucid/anime-indigo-lane-viewer.html` to play the tour, look around, or move through the reconstruction. Each replay has a PLY for SuperSplat.

```sh
run="$(mktemp -d)"
for scene in ghibli-tea-valley anime-indigo-lane; do
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python build_animated_village.py \
    --input "inputs/$scene.json" --sdxl models/SDXL --depth models/DA2-small --output "$run/$scene"
  python export_splats.py "$run/$scene/world.npz" "$run/$scene/$scene.ply" --include-background
done
```

## Three-scene rerun with depth-gated color repair

The rerun uses the existing SDXL Base 1.0 prompts, seeds and saved Gaussian worlds from the three scene builds. Each scene gets three new SDXL proposals at its original left, right and retreat views. The inputs are reprojected from the stored scene and split into depth bands before continuing the visible contours. For the two villages, we detect both nested source footprints and bridge the strip between them in a single edit. The original stonework, roofs, paths and skyline on both sides guide the fill. In the pasture we preserve the animal cores and restrict the texture update to the surrounding scene.

Depth Anything V2 Metric Outdoor Small estimates the proposal's depth. The existing scale fit and camera-ray alignment calibrate the estimate to the scene. Only existing splats whose observed depth agrees with the proposal receive RGB updates, and the output keeps the original means, covariance, opacity and normals byte for byte. The source and aligned frames are recorded alongside the full same-camera renders.

| Scene | RGB jump at four extra route samples | Recolored splats | Tour |
| --- | ---: | ---: | ---: |
| Alpine Pasture | 4.36 → 4.20 | 26,389 | 145 frames |
| Tea Terraces at Golden Hour | 18.99 → 9.45 | 70,540 | 97 frames |
| An Evening on Indigo Lane | 49.10 → 28.16 | 62,000 | 97 frames |

RGB jump is the mean absolute difference in 8-bit RGB at fixed pairs around the selected source boundaries. The village pairs cross both strip edges with compatible depth and sufficient initial contrast. The pasture pairs use the narrower anchor join. The table compares each scene to its own baseline. All three runs used one KCLOUD GRID A100D-20C with a peak sampled use of 13.08 GiB. The pasture improvement is concentrated in the background. A separate test of reduced opacity on 737 questionable pasture splats showed limited silhouette improvement on both sides, so we kept the saved geometry. Open the local replay to move around the scene or import its PLY into SuperSplat.

[Three-scene comparison](figures/scene-layer-repaint/three-scenes-before-after.jpg) · [Pasture tour comparison](assets/meadow-layered-pair.mp4) · [Tea village tour comparison](assets/ghibli-tea-valley-layered-pair.mp4) · [Indigo lane tour comparison](assets/anime-indigo-lane-layered-pair.mp4)

- **Alpine Pasture** · [World](assets/meadow-layered-world.npz) · [Camera comparisons](figures/scene-layer-repaint/meadow/before-after.jpg) · [SDXL and depth](figures/scene-layer-repaint/meadow/inpaint-and-depth.jpg) · [Run record](evidence/explore/meadow-layer-repaint.json)
- **Tea Terraces at Golden Hour** · [World](assets/ghibli-tea-valley-layered-world.npz) · [Camera comparisons](figures/scene-layer-repaint/ghibli-tea-valley/before-after.jpg) · [SDXL and depth](figures/scene-layer-repaint/ghibli-tea-valley/inpaint-and-depth.jpg) · [Run record](evidence/village/ghibli-tea-valley-layer-repaint.json)
- **An Evening on Indigo Lane** · [World](assets/anime-indigo-lane-layered-world.npz) · [Camera comparisons](figures/scene-layer-repaint/anime-indigo-lane/before-after.jpg) · [SDXL and depth](figures/scene-layer-repaint/anime-indigo-lane/inpaint-and-depth.jpg) · [Run record](evidence/village/anime-indigo-lane-layer-repaint.json)

The first and final runs used the same three seeds per scene. The narrower first guides ran nine SDXL calls overall, and the final guides ran nine more. We selected the final guides after checking both the photographed source boundary and additional route frames. The settings file stores the strip widths, generation strengths, candidate blend settings and validation positions. The scene-specific inputs above store all generation prompts and seeds. [Rerun settings](inputs/scene-layer-repaint.json) · [Part of the geometry reference used for depth registration](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L451-L484)

Run from this directory with the existing KCLOUD CUDA and model environment.

```sh
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src
run="$(mktemp -d)"
python repaint_scene_layers.py --input inputs/meadow-lucid.json \
  --settings inputs/scene-layer-repaint.json --base assets/meadow-lucid-world.npz \
  --route evidence/explore/world.json --anchor-image figures/anchor.png \
  --subject-config inputs/meadow-multiview.json --sdxl models/SDXL \
  --depth models/DA2-small --output "$run/meadow"
for scene in ghibli-tea-valley anime-indigo-lane; do
  python repaint_scene_layers.py --input "inputs/$scene-lucid.json" \
    --settings inputs/scene-layer-repaint.json --base "assets/$scene-lucid-world.npz" \
    --route "evidence/village/$scene-build.json" --sdxl models/SDXL \
    --depth models/DA2-small --output "$run/$scene"
done
for scene in meadow ghibli-tea-valley anime-indigo-lane; do
  python export_splats.py "$run/$scene/world.npz" "$run/$scene/scene.ply" --include-background
  ffmpeg -i "assets/$scene-lucid-tour.mp4" -i "$run/$scene/tour.mp4" \
    -filter_complex 'hstack=shortest=1' -an -c:v libx264 -crf 18 -pix_fmt yuv420p \
    -movflags +faststart "$run/$scene/pair.mp4"
done
```

When local exports are present, `replay/scene-layer-repaint/<scene>/viewer.html` opens both versions at the same camera. The same directory holds the PLY and the lossless fresh reprojection, mask, guide, decoder, composite and aligned depth PNGs.

## LucidDreamer depth alignment on the three saved scenes

The previous color repair estimated depth to validate RGB updates. This pass uses the same three color-repaired worlds and commits the depth corrections to the Gaussian centers. We reimplement the matching objective and boundary correction in the official LucidDreamer repository. The only requirements are the saved scene, route and the existing CUDA rasterizer. [LucidDreamer implementation, scale and ray correction](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L427-L487)

At each original inspection camera, the anchor and extension layers are rendered separately. We use stable, co-visible pixels near each join and extrapolate the trusted side in inverse depth. These estimates provide 3D matches on the extension side. We solve the squared coordinate residual for one scalar in camera-centered coordinates. We then project the remaining boundary residual onto each viewing ray, set the correction to zero at the four image corners, and interpolate it within the seam band.

We fuse depth offsets across the three fitting cameras and move the eligible extension splats along the original camera ray. The covariance scales with depth to preserve the projected footprint. The anchor positions, stored RGB, normals, opacities and splat counts are identical to the color-repaired inputs. The stronger pasture candidates reduced scene coverage, so the selected strength is 0.38. Both villages use 0.95.

| Scene | Mean absolute relative depth error at separate route views | Moved splats |
| --- | ---: | ---: |
| Alpine Pasture | 5.59% → 5.14% | 29,182 |
| Tea Terraces at Golden Hour | 2.72% → 0.91% | 40,127 |
| An Evening on Indigo Lane | 2.88% → 1.20% | 37,947 |

The reference is an extrapolated surface from the unedited scene. We measure the same ray pairs before and after, on views excluded from the alignment fit. Five separate route views contributed for the tea village and six each for the other scenes. The table describes continuity at the sampled joins. The pasture's unseen cow backs still show artifacts. All Gaussian worlds and tour frames in this pass were generated on KCLOUD, and a repeat produced identical world files.

[Depth-change overview](figures/lucid-depth/three-scenes-depth-change.jpg) · [Pasture comparison video](assets/meadow-lucid-depth-pair.mp4) · [Tea village comparison video](assets/ghibli-tea-valley-lucid-depth-pair.mp4) · [Indigo lane comparison video](assets/anime-indigo-lane-lucid-depth-pair.mp4)

- **Alpine Pasture** · [Depth maps](figures/lucid-depth/meadow/depth-before-after.jpg) · [RGB comparison](figures/lucid-depth/meadow/rgb-before-after.jpg) · [Gaussian world](assets/meadow-lucid-depth-world.npz) · [Run record](evidence/explore/meadow-lucid-depth.json)
- **Tea Terraces at Golden Hour** · [Depth maps](figures/lucid-depth/ghibli-tea-valley/depth-before-after.jpg) · [RGB comparison](figures/lucid-depth/ghibli-tea-valley/rgb-before-after.jpg) · [Gaussian world](assets/ghibli-tea-valley-lucid-depth-world.npz) · [Run record](evidence/village/ghibli-tea-valley-lucid-depth.json)
- **An Evening on Indigo Lane** · [Depth maps](figures/lucid-depth/anime-indigo-lane/depth-before-after.jpg) · [RGB comparison](figures/lucid-depth/anime-indigo-lane/rgb-before-after.jpg) · [Gaussian world](assets/anime-indigo-lane-lucid-depth-world.npz) · [Run record](evidence/village/anime-indigo-lane-lucid-depth.json)

```sh
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src
run="$(mktemp -d)"
python align_lucid_scene_depth.py --input inputs/meadow-lucid.json \
  --settings inputs/lucid-scene-depth.json --base assets/meadow-layered-world.npz \
  --route evidence/explore/world.json --anchor-image figures/anchor.png \
  --subject-config inputs/meadow-multiview.json --output "$run/meadow"
for scene in ghibli-tea-valley anime-indigo-lane; do
  python align_lucid_scene_depth.py --input "inputs/$scene-lucid.json" \
    --settings inputs/lucid-scene-depth.json --base "assets/$scene-layered-world.npz" \
    --route "evidence/village/$scene-build.json" --output "$run/$scene"
done
for scene in meadow ghibli-tea-valley anime-indigo-lane; do
  python export_splats.py "$run/$scene/world.npz" "$run/$scene/scene.ply" --include-background
  ffmpeg -i "assets/$scene-layered-tour.mp4" -i "$run/$scene/tour.mp4" \
    -filter_complex 'hstack=shortest=1' -an -c:v libx264 -crf 18 -pix_fmt yuv420p \
    -movflags +faststart "$run/$scene/pair.mp4"
done
```

The local comparison viewer and the SuperSplat export are in `replay/lucid-depth/<scene>/`.

## Inputs and results

[anchor-config.json](inputs/anchor-config.json) contains the anchor prompt, negative prompt, and regional attention settings. [expansion.json](inputs/expansion.json) records the procedural cameras, landscape prompts, and selected seed. The pipeline starts from text and seeds, and generates its RGB-D references and edit masks. We used an LLM for text prompt brainstorming and Codex for implementation and drafting.

Seven anchor candidates used seeds 241107–241113. We selected 241113 for its separated grazing animals and clearly visible cabin. A KCLOUD replay reproduced the anchor PNG hash. The three small-scene inpaints used seeds 241213, 241313, and 241413. Expansion generated three landscape guides at 243113–243115 and 18 posed observations at 242113–242130. [Experiment records](evidence/)

| World | Gaussians | Mean support | Minimum |
| --- | ---: | ---: | ---: |
| Small meadow | 202,703 | 76.49% | 62.27% |
| Expanded primary geometry | 442,211 | 92.20% | 88.08% |
| Primary geometry with disocclusion repair | 455,790 | 94.84% | 92.11% |
| Final depth-layered render | 499,305 | 99.99% | 99.92% |

All stages use the same 138 interpolation frames at 960 × 540. Support means accumulated alpha of at least 0.8. The initial 73 frames were used to check support loss, foreground intrusion, and RGB drift. The recorded peak was 13.52 GiB on one 20 GB KCLOUD vGPU. The cows are stationary and their silhouettes can break at wider angles.

## Reproduce on KCLOUD

Use Linux, Python 3.12, one 20 GB NVIDIA CUDA vGPU, a CUDA 12.4 toolkit, a C++ toolchain, and FFmpeg for the MP4. Run from this directory. The helper downloads pinned public checkpoints and checks the recorded weight hashes. The model directory can also contain a matching local `SDXL/` and `DA2/` cache.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python models.py models --download
mkdir -p replay
CUDA_VISIBLE_DEVICES=0 ./reproduce.sh models replay/meadow-generated
python export_figures.py replay/meadow-generated figures --video replay/meadow-generated/meadow-tour.mp4
```

Use a fresh output directory. The script generates the selected anchor batch, the small world, and the three expansion stages. Earlier anchor candidates can be generated with the same CLI using `--seeds 241107 241108 241109`. The report and local verification use archived KCLOUD outputs. The packaged code comes from the project's meadow release. Intermediate run records preserve the hashes of the source revisions used for those stages.

The A4 report uses the official NeurIPS 2026 preprint style. Place the unmodified `neurips_2026.sty` next to the source and run `latexmk -pdf writeup-draft.tex`. Fill the team information and name the final file `Team_{TEAM ID}_writeup.pdf`. [NeurIPS style](https://neurips.cc/Conferences/2026/CallForPapers) · [CreativeGen submission rules](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit)

## Meadow panorama comparison on KCLOUD

We applied the village's shared-view inpainting and ray registration to the pasture's lateral joins. The rear camera provides one padded panorama with fixed context on both sides. SDXL Base repaints the overlap and DA2 calibrates its depth against the saved primary scene. The selected run projects the RGB correction onto 22,296 visible Gaussians using their depth agreement. Geometry replacement in the first proposal produced a thin gap in the rear view. The comparison run retains the positions, opacities, and layer order of all 499,305 splats.

The clip uses the original 145-frame track at 960 × 540 and 12 fps. SDXL and DA2 inference and both matched renders ran on one KCLOUD GRID A100D-20C with gsplat 1.5.3. The sampled device memory peak was 14.25 GiB. On held-out overlap pixels, the median relative depth error changes from 15.46% after the global fit to 1.68% after local ray correction. The mean 8-bit channel difference across the rear rim changes from 5.31 to 5.18. It increases at the three checked oblique poses. Both replays have 99.99% mean support. Cow silhouettes still break at oblique views. [Camera comparison](figures/meadow-panorama.png) · [Server record](evidence/explore/panorama.json)

The comparison viewer is `replay/meadow/panorama-viewer.html` when the local replay is available. Use **이전 버전** and **파노라마 정합** at the same camera pose. The following command generates the comparison from the bundled depth-layered baseline.

```sh
panorama_scratch="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python meadow_panorama.py \
  --input inputs/meadow-panorama.json --base assets/meadow-world.npz \
  --route evidence/explore/world.json --sdxl models/SDXL --depth models/DA2-small \
  --output "$panorama_scratch/run"
```

## Stylized village pilot

The full positive and negative prompts for both SDXL text encoders are in [village.json](inputs/village.json). The output is an original hand-painted animation-style village. A single 1024 × 576 anchor uses seed 27641, 28 steps, and CFG 6.5. The visibility check compares the anchor-only and expanded scene along the same 72-frame route.
The two coarse wide proposals were held. Trimming the already generated wide-right proposal
removed 1,443 conflicting splats and raised route support from 82.03% to 89.71% with zero
remaining violations in the protected view. The native-resolution run selected the nearer
right pose and reached 89.45%. Both tested left proposals exceeded the held-out depth limit.
The trimmed wide-right proposal provides the input for the movement experiment below.

The archived pilot used an Apple M4 Pro with PyTorch 2.9.1, Diffusers 0.36.0, Transformers 4.57.3, and Accelerate 1.13.0. The following commands replay it on KCLOUD. Install the listed runtime libraries and FFmpeg. The checkpoint helper downloads the village depth model with `python models.py models --download --with-village`.

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python village.py \
  --input inputs/village.json --sdxl models/SDXL --depth models/DA2-small \
  --device cuda --ranking coarse-trim --output replay/village-generated
python export_figures.py replay/meadow-generated figures --village replay/village-generated
python export_splats.py replay/village-generated/world.npz replay/village-generated/village.ply
```

Use `--ranking coarse` for the initial wide-view trials or `--ranking native` to test resolution-matched ranking with selective footprint removal. Use separate output paths. The stored [pilot records](evidence/village/) capture the candidates, thresholds, and per-frame support.

## Inpainting along village camera movement

The [route input](inputs/village-route.json) specifies turns of 15° in each direction, a 2 m advance, and a 1.25 m retreat. We render each target pose using the current Gaussian scene and inpaint connected weak-opacity areas. A narrow overlap ring permits blending, and RGB outside the edit remains fixed. A candidate joins the primary cloud only after depth alignment and protection checks. For residual holes, the second pass reflects observed edge texture to initialize SDXL inpainting, then renders the resulting lower-confidence splats beneath the primary scene.

Across 97 matched frames, mean low-opacity area (alpha below 0.35) fell from 5.31% to 0.15%. Mean support (alpha at least 0.8) rose from 89.72% to 95.48%. A color check identified a flat, matte-like right strip in the provisional result. Re-inpainting that strip reduced the matte-like area from 20.48% to 0.43% at that camera. The original anchor Gaussians were retained. The protection test uses the trusted part of the input, and the run record also reports changes against the complete original view. Residual gaps and stylized boundaries remain at the edges.

The [saved input world](assets/village-base.npz) comes from the trimmed wide-right pilot. The [movement record](evidence/village/movement.json) stores the generation schedules, camera poses, seeds, depth outcomes, and matched render measurements. The [before-and-after figure](figures/village-movement.png) uses the same four camera poses in both rows.

```sh
route_scratch="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python village_route.py \
  --input inputs/village.json --route inputs/village-route.json \
  --base assets/village-base.npz --sdxl models/SDXL --depth models/DA2-small \
  --device cuda --output "$route_scratch/run"
python export_splats.py "$route_scratch/run/world.npz" "$route_scratch/village.ply" --include-background
```

## Ray alignment and seam repair

We refine the saved movement world from a padded view that sees both sides of the boundary in one camera. Overlapping pixels pair the existing Gaussian depth with the DA2 prediction. We fit a robust depth scale and shift, interpolate the remaining depth residuals with depth-sensitive weights, and move centers along the corresponding camera rays. The reprojection stays fixed at the alignment camera while other camera locations can show different parallax. [LucidDreamer, Section 3.1](https://arxiv.org/html/2311.13384#S3.SS1) · [Reference implementation](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/main/luciddreamer.py#L372-L437)

We mark the boundary where the primary surface meets earlier synthesized content and set the local strip half-width to projected ε = 0.28 m. The pipeline removes 6,833 splats in that strip. Same-depth neighbors guide masked SDXL Base inpainting, then DA2 and ray alignment supply depth for the 10,316 replacement splats. The same depth field moves 14,097 earlier background centers. Two additional masked passes address residual low-opacity regions at the advance and retreat cameras. The input config records prompts and seeds for all three calls. [Refinement input](inputs/village-refine.json) · [Unrefined movement world](assets/village-movement-base.npz)

On 17,387 boundary pixels in disjoint image tiles, median relative depth error against the prior Gaussian scene fell from 18.67% after global scale and shift to 1.37% after ray correction. The table compares matched pixels across the previous seam in three additional poses with both camera translation and rotation. The depth column reports the median relative jump. RGB is the mean absolute per-channel difference on the 0–255 scale.

| Pose | Depth before | Depth after | RGB before → after |
| --- | ---: | ---: | ---: |
| Left turn | 42.9% | 1.8% | 11.8 → 5.4 |
| Right turn | 37.9% | 1.3% | 14.3 → 5.6 |
| Retreat | 36.4% | 0.9% | 13.8 → 6.7 |

Across the full 97-pose route, mean low-opacity area changed from 0.15% to 0.04%. The main advance and retreat cameras changed from 0.42% to 0.42% and from 1.06% to 0.04%, respectively. The metrics measure continuity against the reconstructed scene. Inferred surfaces beyond the original view still have uncertain depth. [Experiment record](evidence/village/refinement.json) · [Matched renders](figures/village-seams.png)

The saved intermediate ray-aligned scene is the baseline for the final comparison. The commands below reproduce this intermediate refinement. The next section reproduces the current replay and PLY. The refinement was run on one Apple M4 Pro with SDXL on Metal and DA2 on the CPU. The CLI also supports the CUDA environment above with `--device cuda`.

```sh
refine_scratch="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python village_refine.py \
  --input inputs/village-refine.json --route inputs/village-route.json \
  --base assets/village-movement-base.npz --sdxl models/SDXL --depth models/DA2-small \
  --device cuda --output "$refine_scratch/run"
```

The refinement run writes its HTML viewer, MP4, matched views, and metrics to the specified output directory.

## Continuous village panorama on KCLOUD

The narrow repair aligned depth but left visible changes in brushwork and several rim traces. We retain the center of the anchor and regenerate its surroundings jointly in one padded (1152 × 648) view. We reflect reliable RGB inward from the anchor and the existing exterior to initialize a wide overlap with continuous color. SDXL repaints the shared surroundings, then targeted upper and lower masks continue the sky and meadow. DA2 estimates depth on that full image. We fit the common depth gauge and interpolate same-ray overlap residuals before lifting the result. The Gaussian scene uses a single depth-sorted set with 26,553 original center splats and 176,243 splats overall. An additional advance-view pass targets residual occlusion holes.

The final model inference ran on one KCLOUD GRID A100D-20C with PyTorch 2.6.0+cu124, CUDA 12.4, and Diffusers 0.36.0. PyTorch's peak allocation was 9.50 GiB and its peak reservation was 12.16 GiB. We evaluated five KCLOUD candidates with seeds 32651–32655 across different overlap widths and repaint regions. Seed 32655 provided the most coherent left and right surrounds while preserving the center composition. Seeds 32659, 32660, and 32658 are the selected run's sky, ground, and advance passes. [Prompts and seeds](inputs/village-panorama.json) · [KCLOUD record](evidence/village/panorama.json)

Mean low-opacity area over the same 97 frames changes from 0.039% to 0.047%. The share with alpha at least 0.8 changes from 95.85% to 93.94%. In a fixed 10 px band around the projected old rim at the held-out retreat pose, the area with alpha below 0.8 changes from 3.70% to 0.98%. Median relative depth error on the held-out overlap goes from 18.88% after the global fit to 2.33% after local ray correction. The paired renders show the texture changes where the new surroundings meet the retained village. [Before and after](figures/village-panorama.png)

Open `replay/village/viewer.html` and use **이전 버전** and **연속 재생성** to compare the two scenes at the same pose. Use the four inspection buttons or move and look freely. The command below exports the stored final Gaussian scene for SuperSplat.

```sh
python export_splats.py assets/village-world.npz replay/village/village.ply
```

With the above KCLOUD environment and the official model directories available, run the selected experiment from the submission directory.

```sh
panorama_scratch="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python village_panorama.py \
  --input inputs/village-panorama.json --route inputs/village-route.json \
  --base assets/village-ray-base.npz --anchor-world assets/village-movement-base.npz \
  --anchor-image figures/village-anchor.png --sdxl models/SDXL --depth models/DA2-small \
  --device cuda --output "$panorama_scratch/run"
```

## Resources

- [SDXL Base 1.0 weights and license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [SDXL paper](https://arxiv.org/abs/2307.01952)
- [Depth Anything V2 Metric Outdoor Large checkpoint and license](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf) · [Depth Anything V2 paper](https://arxiv.org/abs/2406.09414) · [Metric Outdoor Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf)
- [3D Gaussian Splatting paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [gsplat 1.5.3](https://docs.gsplat.studio/versions/1.5.3/)
- [PyTorch](https://pytorch.org/) · [Diffusers 0.35.2](https://github.com/huggingface/diffusers/tree/v0.35.2) · [Transformers 4.55.4](https://github.com/huggingface/transformers/tree/v4.55.4) · [Accelerate](https://github.com/huggingface/accelerate) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [OpenCV](https://opencv.org/) · [Pillow](https://python-pillow.org/) · [FFmpeg](https://ffmpeg.org/)
