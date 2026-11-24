# Text-to-3D Generation of Persistent Static Worlds

Generate a static 3D world from text. As a moving camera reveals new surfaces, update one persistent 3D state. Test support and parallax at held-out viewpoints and check whether the original surfaces survive a return to the starting pose.

[한국어](README.ko.md) · [Design and implementation PDF](docs/worldgen-design.pdf) · [Experiment reports PDF](docs/worldgen-experiments.pdf) · [Design LaTeX](docs/worldgen-design.tex) · [Experiments LaTeX](docs/worldgen-experiments.tex)

The existing experiments cover pose diagnostics, fixed-camera reconstruction, SDXL completion, and LoRA training on public view pairs. The outdoor DL3DV adapter reduced held-out RGB error and increased sparse depth error. The town prompt comparison was a creative pilot. The harbor S00–S01 run added part of the quay and preserved both arches on return. Its final held-out stereo pair had zero verified matches, and four of 44 path samples met the walkability criteria. [Experiment 4](docs/experiment-04/README.md) · [Harbor expansion and return](docs/experiment-04/harbor-s00-s01.md)

## Inputs and output

- **Creative run.** Generate the initial RGB from team-authored prompts, seeds, and optional rough layouts or masks. Use a layout to guide scene placement and the camera. Share one scene description across views within the same region.
- **Benchmark run.** Start from the supplied RGB and drive the same expansion loop with the benchmark cameras and scene descriptions.
- **Saved world.** Store Gaussians with observation provenance and keyframes with RGB, depth, validity mask, camera, and seed. Render held-out and return views with gsplat.

## World expansion

1. Estimate axial depth with DA3. Unproject the initial frame with the recorded intrinsics and pose to initialize the world.
2. Render the current world at the next camera to get RGB, depth, and alpha. When a region lacks support, pass the render, mask, and fixed local scene description to the four-channel SDXL Base inpainting pipeline. [SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [Diffusers inpainting implementation](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py#L1513-L1532)
3. Align the new depth to overlapping surfaces. Reproject candidate samples into prior views and add the surfaces that pass depth, occlusion, and duplicate checks. The cafe and harbor pilots initialized Gaussians with DA3METRIC-LARGE depth, fused one layer at a time, and rendered with gsplat. [DA3 model table](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-cards) · [gsplat](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)
4. Check support along the new route and parallax at held-out cameras. At the original pose, compare a render of the expanded world with the starting render.

## Public benchmarks and training

- **Hypersim.** Use the official scene splits for axial depth, reprojection, and held-out geometry. If the completion model needs fine-tuning, reproject source RGB-D from training scenes to produce partial RGB and a mask, then use the target RGB as supervision. Include predicted-depth masks and warps in validation. [Hypersim](https://github.com/apple-aiml-research/ml-hypersim)
- **WorldScore-Static.** Evaluate expansion from the benchmark's starting image, camera path, and next-scene text. The first target is a photorealistic static subset of 20 cases with two seeds. Check the Hypersim sources for overlap with any fine-tuning scenes. [WorldScore](https://haoyi-duan.github.io/WorldScore/)
- **Existing diagnostics and outdoor evaluation.** Reuse RE10K reconstruction checks, Replica RGB-D occlusion and completion checks, and the fixed DL3DV 4/1/2 split. Mip-NeRF 360 is an optional held-out RGB rendering benchmark for outdoor scenes. [Replica](docs/experiment-03/replica/README.md) · [DL3DV](docs/experiment-04/README.md#dl3dv-실외-데이터-준비) · [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)

Runs that start from public images are internal research evaluations. Use course-eligible data for submission fine-tuning. Record each model's actual checkpoint, revision or hash, terms, active features, and outputs. The baseline uses SDXL Base and depth estimation from the GS-free DA3METRIC-LARGE and DA3-BASE variants. [CreativeGen rules](https://generative-models.kaist.ac.kr/creativegen/#important-notes) · [Model review in the design report](docs/worldgen-design.pdf)

## Next experiments

1. Verify Hypersim depth and camera conventions, then measure held-out geometry with frozen SDXL Base and DA3.
2. Reuse the harbor round trip as a regression case. On the WorldScore-Static subset, hold the text, cameras, seeds, and generation cap fixed. Compare B0 (initial world), B1 (simple accumulation), B2 (overlap alignment), and Full (confidence and occlusion checks with prior observations preserved). Record held-out support, return errors, failures, generation latency, rendering FPS, and peak VRAM.
3. If the comparison identifies completion as the bottleneck, fine-tune a team-trained LoRA with the existing four-channel conditioning. Evaluate the adapter in the same world loop. Reuse the evaluated pipeline on the authored route and reproduce it on a single 20 GB GPU.

The Hypersim loader and WorldScore evaluation integration are planned. [Experiment report](docs/worldgen-experiments.pdf)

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

Store final report PDFs and their LaTeX sources under `docs/`. The combined experiments report reads `results.tex` from `docs/experiment-01/` through `docs/experiment-04/`.
