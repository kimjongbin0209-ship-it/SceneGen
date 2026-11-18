# Walkable 3D World Generation from Rough Maps

Generate a single-floor world that stays spatially and visually coherent as the camera moves through corridors, turns corners, and revisits a location. World generation is a separate CreativeGen project from the 360° panorama viewer.

[한국어](README.ko.md) · [Integrated design PDF (Korean)](docs/worldgen-design.pdf) · [LaTeX source](docs/worldgen-design.tex)

All six design stages are approved. The first milestone runs all six stages with frozen SDXL Base to establish a reference world. The team-trained LoRA and minimum-pose comparisons follow that milestone. The current checks use example geometry and synthetic depths. Scene quality and GPU measurements are pending implementation.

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

- **RE10K.** Sample view pairs from indoor clips in the official training split. Use held-out videos to verify cameras and sparse-view reconstruction. The released camera metadata carries CC BY 4.0. Verify training permissions for each source video and record its frame IDs and terms. [RealEstate10K](https://google.github.io/realestate10k/download.html)
- **DL3DV-10K.** Build training pairs from RGB and COLMAP poses in indoor scenes outside DL3DV-140. Use indoor scenes in DL3DV-140 for reconstruction and completion during movement. [DL3DV-140](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) · [Terms of use](https://github.com/DL3DV-10K/Dataset/blob/main/License.md)
- **Replica RGB-D.** Use as a supplementary dataset. Rendered ground-truth depths and camera trajectories help diagnose DA3 depth, registration, and occlusion errors. [Replica RGB-D data and evaluation](https://github.com/cvg/nice-slam#reconstruction-error)

Experiments that take public RGB or RGB-D as input are independent research benchmarks. Split data by source video or scene ID. Fine-tune on captured frames whose terms permit training, and use held-out frames only to compute metrics. Reproduce CreativeGen submission worlds from team-authored prompts, seeds, and rough maps and the pipeline's own observations. [CreativeGen rules](https://generative-models.kaist.ac.kr/creativegen/#4-data-and-inputs)

## SDXL LoRA training

Use indoor RE10K and DL3DV training pairs. Calibrate DA3 depth with map anchors or by triangulating between the reference and a separate input frame. Use the target frame as supervision and retain pairs with reliable depth support. Reproject source RGB and calibrated depth into the target camera to build the preservation mask.

At a sampled noise level, use the captured target latent in the editable region and the reprojected latent in the preserved region. Train a standard U-Net attention LoRA with SDXL's noise-prediction loss on the editable region, including the seam. Freeze the base weights, VAE, and both text encoders. Once the reference world works, test the adapter on reference and completion shots that use earlier views, with the same map initialization, mask, scheduler, steps, strength, and seed as the base. Keep automatic map generation and the first reference on SDXL Base. [Diffusers SDXL LoRA example](https://github.com/huggingface/diffusers/blob/v0.35.2/examples/text_to_image/train_text_to_image_lora_sdxl.py) · [CreativeGen rules](https://generative-models.kaist.ac.kr/creativegen/#faq)

## Experiment sequence

1. **Validate camera poses.** Convert dataset cameras to a common convention and check reprojection and overlap. Fix main, auxiliary, and evaluation poses for authored maps that cover turns and paths.
2. **Validate 3D reconstruction.** Fuse DA3 depths, colored points, and Gaussians from captured RGB at fixed poses, one view at a time. Compare shared surfaces and held-out views before and after affine alignment. Use the same RGB-D for the point-based and floor-and-wall mesh hybrid comparison.
3. **Complete holes while moving.** Start from the same initial world and complete unseen surfaces one view at a time around a corner. Use WonderWorld's depth evaluation as a reference for comparing scale-and-shift correction and affine alignment at seams. [WonderWorld](https://kovenyu.com/wonderworld/)
4. **Generate the full world.** Use SDXL Base to verify an out-and-back route on an authored map and the automatic map path. Replay the route from saved Gaussians. For individual shots, fix poses, guides, resolution, and sampler settings to compare SDXL Base and LoRA on preserved RGB, seam depth error, image latency, and actual U-Net calls. Measure editable-region RGB error on held-out captured frames. Compare full world runs at the same inputs and pose budget. In each run, build guides from that world's own observations and measure peak GPU memory.
5. **Reduce the pose budget and compare training strategies.** Rebuild the world for each budget. Use identical poses when assessing the adapter or the affine alignment strategy. Report the smallest tested budget meeting the preset coverage, consistency, and occlusion criteria.

Count distinct main, auxiliary, completion, and extra calibration poses. Use the same retry cap for comparisons and count every same-pose retry as an SDXL call. Fix evaluation scenes and poses in advance, and set acceptance thresholds on separate development scenes.

Measure coverage on the same rays to expected walls and floors in the evaluation views. Count a surface toward coverage when its depth has observation support. Record occluded surfaces, rendering holes, and map conflicts separately.

## KCLOUD 20 GB inference

The single-vGPU limit applies to reproducing the poster and write-up outputs. The reproduction run includes SDXL generation, DA3, per-view affine fitting, and the final render. It loads the trained adapter when used. Measure offline LoRA training separately. [CreativeGen reproducibility rule](https://generative-models.kaist.ac.kr/creativegen/#5-outputs-and-reproducibility)

Run one image at a time. Use an FP16 U-Net and Diffusers' model CPU offload, then run DA3 and release its GPU tensors before fitting the current affine transform. Keep the full world on CPU or disk. Load only relevant spatial regions for gsplat, including for final renders. The FP16 U-Net weights occupy about 5.14 GB on disk and DA3METRIC-LARGE's 350M parameters correspond to about 0.70 GB in 16-bit precision. Peak memory also depends on activations, CUDA buffers, and the number of visible splats and tile intersections. [SDXL U-Net weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/unet/diffusion_pytorch_model.fp16.safetensors) · [DA3 models](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) · [Diffusers offload](https://huggingface.co/docs/diffusers/en/optimization/memory#model-offloading)

Start verification at 1024 × 1024 on one KCLOUD vGPU. Measure device usage and PyTorch's allocation and reservation peaks through model switches, late completion, and the final render. Repeat the run to check memory accumulation, and verify each configuration used for submission. The memory budget looks feasible with staged execution and local rendering. KCLOUD measurements are pending. If training on the same GPU, start with a single-image microbatch, mixed precision, and gradient checkpointing and measure through an optimizer update. [PyTorch CUDA memory](https://docs.pytorch.org/docs/2.9/torch_cuda_memory.html)

The integrated design includes the L-corridor camera example, the registration equations, the completion rules, and references.

## Build the design PDF

Use TeX Live with XeLaTeX, `latexmk`, and the Korean language collection (`collection-langkorean`), which provides the UnDotum font. Run from the repository root.

~~~sh
cd worldgen
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build docs/worldgen-design.tex
~~~

The build writes `build/worldgen-design.pdf`.
