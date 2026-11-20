# Walkable 3D World Generation from Rough Maps

Generate a single-floor world that stays spatially and visually coherent as the camera moves through corridors, turns corners, and revisits a location. World generation is a separate CreativeGen project from the 360° panorama viewer.

[한국어](README.ko.md) · [Design and implementation PDF](docs/worldgen-design.pdf) · [Experiments 1–3 PDF](docs/worldgen-experiments.pdf) · [Design LaTeX](docs/worldgen-design.tex) · [Experiments LaTeX](docs/worldgen-experiments.tex)

Experiments 1–3 cover fixed-budget pose diagnostics, fixed-camera reconstruction, and SDXL completion, including replication on Replica RGB-D. Experiment 4 validates standard LoRA on Replica pairs and compares matching on outdoor DL3DV pairs. For the authored small town, we compared four prompts and generated two worlds, each from 16 SDXL Base references fused one at a time with DA3. We rendered the same 19.7-second out-and-back route and compared nearby facade depths. [Experiment 4 and the small-town world](docs/experiment-04/README.md#자작-소도시-월드)

## Inputs and output

- **Scene prompt.** Describe the scene, materials, and appearance.
- **Optional rough map.** Supply a top-down sketch with walkable regions, sight-blocking walls, and a start point. If the prompt is the only input, SDXL Base first generates a color-coded top-down map, which goes through the same grid normalization.
- **World.** Save the normalized map, colored point cloud with observation provenance, Gaussian parameters, camera convention, and evaluation route. Render the saved world from new positions in walkable space and along the evaluation route with gsplat.

## Six-stage design

1. **Normalize the map.** Use a single-layer 2D grid with separate walkability and sight-blocking flags, a start point, and a cell size. Keep the source map and its normalized grid. Check connectivity, openings, and camera clearance.
2. **Choose the 3D representation.** Store XYZ, RGB, confidence, and source information as colored points. Attach covariance and opacity for Gaussian rendering. Compare a floor-and-wall mesh hybrid using the same map and RGB-D references.
3. **Plan a small set of reference views.** Ray-cast candidates along reachable paths, including turns, junctions, and doorways. Cover new path samples while keeping a directed chain of shared surfaces. When a main view needs more geometry, reuse an overlapping view or try nearby front-left, front-right, rear-left, and rear-right candidates. Move the camera center and adjust the yaw slightly toward the same surface to gain parallax. Start with one auxiliary view and add another if it exposes a new face or resolves uncertainty.
4. **Generate references with SDXL Base.** Ray-cast the rough map at the target pose and reproject trusted RGB from the selected earlier view. Use the map render to initialize unknown areas. On the four-channel inpainting path, restore trusted latents after each denoising step and leave a narrow editable boundary. The first view starts from the map and prompt. Each auxiliary view uses its main view. [SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Diffusers inpainting implementation](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py#L1513-L1532)
5. **Align and fuse depth one view at a time.** Estimate axial depth with DA3 and robustly fit its scale and offset to trusted shared surfaces and map anchors. Unproject the result to initialize points and Gaussians. Keep the planned cameras fixed and optimize one bounded affine transform for the incoming layer. Merge matching surfaces, add validated new surfaces, and hold conflicting samples for review. Run SDXL, DA3, and gsplat in sequence, keeping only the active view and relevant overlap on the GPU. [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) · [gsplat](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)
6. **Complete unseen surfaces one view at a time.** Probe reachable views for map-supported surfaces with missing observations. Rank poses by new surface area with sufficient projected context. Reuse the per-step latent restoration to preserve neighboring pixels. Seed new 3D samples from the original hole mask, run DA3 and affine alignment, then test candidates against prior views for depth conflicts and unintended occlusion. Preview and fuse validated samples. Stop at the coverage target, call limit, or when no eligible pose remains. Record the reason and the remaining holes.

Run stages 4 and 5 together for each reference and reuse the registered surfaces in later shots. When a generated view deforms the layout, retry its pose and recheck dependent guides and masks. Regenerate the shots that need to follow the changed surfaces and rebuild the affected fusion. When occlusion prevents coverage, choose a pose that can see the surface.

## Experiment data

- **RE10K.** Held-out videos supplied an internal check of camera poses and sparse-view reconstruction. [RealEstate10K](https://google.github.io/realestate10k/download.html)
- **DL3DV-10K.** Prioritize outdoor streets and building exteriors for the small-town world. Select training and development scenes outside DL3DV-140 and held-out scenes within it. [Seven-scene outdoor split and preflight](docs/experiment-04/README.md#dl3dv-실외-데이터-준비) · [DL3DV-140](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) · [Terms of use](https://github.com/DL3DV-10K/Dataset/blob/main/License.md)
- **Replica RGB-D.** Ground-truth depth and camera trajectories in Apartment-0 and Hotel-0 supported internal reconstruction, doorway completion, and occlusion checks. [Replica RGB-D results](docs/experiment-03/replica/README.md)

Experiments that take public RGB or RGB-D as input are independent research benchmarks. Split data by source video or scene ID. Fine-tune on captured frames whose terms permit training, and use held-out frames only to compute metrics. Reproduce CreativeGen submission worlds from team-authored prompts, seeds, and rough maps and the pipeline's own observations. [CreativeGen rules](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)

## SDXL LoRA training

Use eligible DL3DV training pairs. Calibrate DA3 depth with map anchors or by triangulating between the reference and a separate input frame. Use the target frame as supervision and retain pairs with reliable depth support. Reproject source RGB and calibrated depth into the target camera to build the preservation mask.

At a sampled noise level, use the captured target latent in the editable region and the reprojected latent in the preserved region. Train a standard U-Net attention LoRA with SDXL's noise-prediction loss on the editable region, including the seam. Freeze the base weights, VAE, and both text encoders. Test the adapter on held-out view pairs and on world-generation shots conditioned on earlier views. For each comparison, fix the map initialization, mask, scheduler, steps, strength, and seed. Use SDXL Base for automatic map generation and the first reference. [Diffusers SDXL LoRA example](https://github.com/huggingface/diffusers/blob/v0.35.2/examples/text_to_image/train_text_to_image_lora_sdxl.py) · [CreativeGen rules](https://generative-models.kaist.ac.kr/creativegen/#faq)

## Experiment sequence

1. **Validate camera poses.** Compare the map rules and learned planner on fixed-budget routes through authored doorways and L-shaped turns. Freeze the selected cameras before rendering and use auxiliary views for triangulation. Use RE10K for internal diagnostics.
2. **Validate 3D reconstruction.** Fuse DA3 depths, colored points, and Gaussians from captured RGB at fixed poses, one view at a time. Compare shared surfaces and held-out views before and after affine alignment. Use the same RGB-D for the point-based and floor-and-wall mesh hybrid comparison.
3. **Complete holes while moving.** Start from the same initial world and complete unseen surfaces one view at a time around a corner. Use WonderWorld's depth evaluation as a reference for comparing scale-and-shift correction and affine alignment at seams. [WonderWorld](https://kovenyu.com/wonderworld/)
4. **Generate the full world.** Use SDXL Base to verify an out-and-back route on an authored map and the automatic map path. Replay the route from saved Gaussians. For individual shots, fix poses, guides, resolution, and sampler settings to compare SDXL Base and LoRA on preserved RGB, seam depth error, image latency, and actual U-Net calls. Measure editable-region RGB error on held-out captured frames. Compare full world runs at the same inputs and pose budget. In each run, build guides from that world's own observations and measure peak GPU memory.
5. **Reduce the pose budget and compare training strategies.** Rebuild the world for each budget. Use identical poses when assessing the adapter or the affine alignment strategy. Report the smallest tested budget meeting the preset coverage, consistency, and occlusion criteria.

Count distinct main, auxiliary, completion, and extra calibration poses. Use the same retry cap for comparisons and count every same-pose retry as an SDXL call. Fix evaluation scenes and poses in advance, and set acceptance thresholds on separate development scenes.

Measure coverage on the same rays to expected walls and floors in the evaluation views. Count a surface toward coverage when its depth has observation support. Record occluded surfaces, rendering holes, and map conflicts separately.

## Experiment 1 on authored maps

At matching view budgets, learned selection increased passing links from **8/60 to 38/60**. Both methods passed **0/12 full routes**. The final bedroom plan passed **6/6** new render seeds with nine views. On four additional maps, learned selection increased passing links from **7/72 to 30/72**. Both planners again passed **0/12 full routes**, and the learned planner's pre-turn link failed in every run. Repeated-texture mismatches and concentrated screen coverage explain the two recurring failure modes. These are SIFT diagnostics on authored renders. [Experiment record, SIFT overlays, and frozen poses](docs/experiment-01/README.md)

Experiment 2 ran DA3 and gsplat on one KCLOUD vGPU with the nine confirmed bedroom cameras. On four held-out views, affine alignment changed paired depth MAE from 7.70 cm to 8.80 cm and coverage from 78.34% to 74.61%. The CUDA device memory peak was 5,543 MiB. [Experiment 2 results and controls](docs/experiment-02/README.md)

Experiment 3 used the same nine-camera initialization and generated one SDXL completion view at a time. Held-out doorway coverage rose from 70.56% to 71.35% with depth calibration and to 73.28% with affine alignment. Route-wide coverage fell in both arms. [Experiment 3 results and failure analysis](docs/experiment-03/README.md)

Run this command from the WorldGen project directory after installing `requirements.txt`.

~~~sh
python -m pose_selection runs/experiment-01/authored-poses-reproduction
~~~

The manifest defines six training, two development, and four test layouts. Each layout has three procedural variations by default. The planner uses map geometry to generate main and auxiliary candidates. An MLP learns from SIFT validation outcomes and additional triangulable surface coverage on the training layouts. Choose the checkpoint by development loss. [Authored layout manifest](pose_selection/layouts.json)

Both methods use the same main-view count and total count, with one distinct auxiliary view per link in this pilot. The run saves `frozen-plans.json` before rendering the test observations. It saves the shared-threshold results in `metrics.json`, the training labels in `labels.npz`, and the checkpoint in `model.npz`.

## Internal RE10K pose diagnostics

The CPU validator takes the prepared RE10K scene archives from [the FineSplat research release](https://huggingface.co/datasets/HyebinKim/RE10K-test). The two archives in [the scene manifest](pose_validation/scenes.json) total about 166 MB. Put them in `data/pose-validation/`. Run from the WorldGen project directory.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pose_validation re10k-development data/pose-validation/test_000c3ab189999a83.tar runs/experiment-01/re10k-development.json
python -m pose_validation re10k-holdout data/pose-validation/test_00d83c48cb78ec83.tar runs/experiment-01/re10k-holdout.json
~~~

The route keeps the manifest's landmarks and initially samples every 24 frames. For each link, use SIFT tracks at a 640 px long edge. Triangulate points from the source and an auxiliary view with at least 1.5° of parallax. Measure median and P90 reprojection error in the target view using the supplied cameras. A link passes at **median ≤ 1.5 px, P90 ≤ 4 px, positive depth in all three cameras for at least 95% of eligible tracks, 60 verified tracks, and at least 17 of 48 occupied grid cells in each endpoint image**. The JSON saves camera parameters, bridge attempts, and unresolved links. An incomplete route returns exit status 2. [Structure-from-Motion Revisited](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf)

| Scene | Passing links | Worst link median / P90 | Minimum tracks / occupied cells |
|---|---:|---:|---:|
| Living room to dining room | 14/14 | 0.50 / 1.19 px | 60 / 17 |
| Doorway to bedroom | 4/12 | 0.41 / 1.15 px | 38 / 11 |

The living-room route added two bridge frames and used 15 main views and 27 distinct poses including auxiliary views. Eight doorway-route links fell short on feature support. DL3DV-140 is the next data expansion. The loader accepts the official scene's `gaussian_splat/images_4` and `gaussian_splat/sparse/0` folders and uses COLMAP to read binary models. [DL3DV-140 release](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark)

### Auxiliary views with sideways motion

Use `--prefer-lateral` to favor greater horizontal motion in the source camera coordinates after screening candidates for common tracks and occupied cells. Among candidates with enough support, the mode first favors viewing-direction changes within 15°. It uses the same acceptance thresholds. Trying all 276 auxiliary frames for each of the eight failed links in the original doorway clip yielded a maximum of 58 verified tracks.

The diagnostic clip `test_0122933cf8ab3317` follows a living-room doorway into a dining area. The initial route passed 28 of 30 links with either selection mode. For frames `00078 → 00084`, the sideways preference raised the median triangulation angle from 2.37° to 3.64°. The selected view also moved farther forward.

~~~sh
python -m pose_validation re10k-sideways-doorway data/pose-validation/test_0122933cf8ab3317.tar runs/experiment-01/re10k-sideways-doorway-lateral.json --prefer-lateral
~~~

Replacing main frame `00144` with nearby frame `00146` and bridging the approach yielded a continuous route with **54/54 passing links, 55 main views, and 81 distinct poses**. Its worst P90 was 1.54 px. The verified triplets and cameras are recorded in `runs/experiment-01/re10k-sideways-doorway-repaired.json`.

## KCLOUD 20 GB inference

The single-vGPU limit applies to reproducing the poster and write-up outputs. The reproduction run includes SDXL generation, DA3, per-view affine fitting, and the final render. It loads the trained adapter when used. Measure offline LoRA training separately. [CreativeGen reproducibility rule](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility)

Run one image at a time. Use an FP16 U-Net and Diffusers' model CPU offload, then run DA3 and release its GPU tensors before fitting the current affine transform. Keep the full world on CPU or disk. Load only relevant spatial regions for gsplat, including for final renders. The FP16 U-Net weights occupy about 5.14 GB on disk and DA3METRIC-LARGE's 350M parameters correspond to about 0.70 GB in 16-bit precision. Peak memory also depends on activations, CUDA buffers, and the number of visible splats and tile intersections. [SDXL U-Net weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/unet/diffusion_pytorch_model.fp16.safetensors) · [DA3 models](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) · [Diffusers offload](https://huggingface.co/docs/diffusers/en/optimization/memory#model-offloading)

Fixed-pose reconstruction and SDXL completion ran within 20 GB on one KCLOUD vGPU. Start full-world verification at 1024 × 1024 and record device usage and PyTorch allocation and reservation peaks from SDXL reference generation through late completion and the final render. Repeat the run to check memory accumulation. If training on the same GPU, start with a single-image microbatch, mixed precision, and gradient checkpointing and measure through an optimizer update. [PyTorch CUDA memory](https://docs.pytorch.org/docs/2.9/torch_cuda_memory.html)

The integrated design includes the L-corridor camera example, the registration equations, the completion rules, and references.

## Build the report PDFs

Use TeX Live with XeLaTeX, `latexmk`, and the Korean language collection (`collection-langkorean`), which provides the UnDotum font. Run from the repository root.

~~~sh
cd worldgen
for report in worldgen-design worldgen-experiments; do
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build "docs/$report.tex" &&
    cp "build/$report.pdf" "docs/$report.pdf" || exit $?
done
~~~

Store final report PDFs and their LaTeX sources under `docs/`. The combined experiments report reads `docs/experiment-01/results.tex`, `docs/experiment-02/results.tex`, and `docs/experiment-03/results.tex`.
