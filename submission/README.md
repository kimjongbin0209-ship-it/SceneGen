# Consistent Text-to-3D Scenes from a Shared Latent Panorama

The three synchronized scenes are submission candidates. They use the same SDXL and Depth Anything V2 checkpoints, seeds, mask widths, renderer and camera path. The positive and negative prompts define each scene. [Candidate files](candidates/README.md) · [NeurIPS write-up draft](writeup-draft.pdf) · [LaTeX source](writeup-draft.tex) · [Generated workflow](figures/unified/ghibli-tea-valley/workflow.jpg)

| Candidate | Tour | Matched comparison | 3D Gaussians  SuperSplat |
| --- | --- | --- | ---  --- |
| Alpine Pasture at Golden Hour | [MP4](candidates/meadow/tour.mp4) | [MP4](candidates/meadow/comparison.mp4) | [NPZ](candidates/meadow/world.npz)  [PLY](candidates/meadow/scene.ply) |
| Tea Terraces at Golden Hour | [MP4](candidates/ghibli-tea-valley/tour.mp4) | [MP4](candidates/ghibli-tea-valley/comparison.mp4) | [NPZ](candidates/ghibli-tea-valley/world.npz)  [PLY](candidates/ghibli-tea-valley/scene.ply) |
| An Evening on Indigo Lane | [MP4](candidates/anime-indigo-lane/tour.mp4) | [MP4](candidates/anime-indigo-lane/comparison.mp4) | [NPZ](candidates/anime-indigo-lane/world.npz)  [PLY](candidates/anime-indigo-lane/scene.ply) |

The 12-second stand-alone tours advance into each scene with a left sweep at 3.25 s and a right sweep at 8.75 s. The comparison videos show the independent-view baseline on the left and the synchronized result on the right, at the same 97 poses and 12 fps. The source/data archive includes the three worlds, SuperSplat PLYs, videos, report source and compiled PDF. [Submission ZIP](CreativeGen-source-data.zip)

## Synchronized generation

The independent-view baseline uses paired depth registration, LucidDreamer ray alignment and depth-gated overlap color repair. Separate SDXL outpaintings can still extend the same mountain or roof in different directions. In the synchronized pipeline, two overlapping crops predict the clean latent at each Euler step. A cosine-weighted average gives both crops one common update in their overlap. Depth Anything V2 Metric Outdoor Small predicts a metric depth map for the entire RGB panorama and the anchor calibrates its scale. The resulting RGB-D map is lifted into one Gaussian field. [MultiDiffusion sampling reference](https://github.com/omerbt/MultiDiffusion/blob/master/panorama.py) · [SyncTweedies reference](https://github.com/KAIST-Visual-AI-Group/SyncTweedies) · [SyncDiffusion paper](https://arxiv.org/abs/2306.05178) · [LucidDreamer depth reference](https://github.com/luciddreamer-cvlab/LucidDreamer/blob/4ddf48563140c4254c8ce566955d12531b46829c/luciddreamer.py#L427-L487)

| Candidate | Mean coverage, independent → synchronized | Mean 8-bit RGB difference at the old joins |
| --- | ---: | ---: |
| Alpine Pasture | 99.919% → 99.999% | 19.18 → 4.99 |
| Tea Terraces | 99.718% → 99.948% | 15.64 → 7.30 |
| Indigo Lane | 99.767% → 99.839% | 30.32 → 34.86 |

Coverage uses every frame on the identical route. The RGB difference samples fixed pixel pairs along the baseline joins at the left turn, right turn and retreat. At the Indigo Lane right turn (5.00 s), a screen region containing 72 pairs spans a white wall and dark timber post in the new render. Those pairs add 5.69 points to the pooled change and the other 1,250 pairs contribute −1.15 points. The original score includes all 1,322 pairs. [Three-scene gallery](figures/unified/three-scenes.jpg) · [Measurements](evidence/unified/selection.json) · [Measured right-turn pixels](figures/unified/anime-indigo-lane/join-diagnostic.jpg) · [Per-view diagnosis](evidence/unified/indigo-lane-join-diagnostic.json)

The study includes five independent builds and four synchronized builds. Final runs use anchor seed 483112, panorama seed 483123 and a 512-pixel overlap. They peaked at 16.21 GiB on a single 20 GB KCLOUD GRID A100D-20C. [Complete positive and negative prompts](inputs/unified-scene.json) · [Earlier prompt trials](evidence/unified/prompt-trials.json)

## Reproduce on KCLOUD

Use Linux, Python 3.12, one 20 GB CUDA vGPU, a CUDA 12.4 toolkit, a C++ toolchain and FFmpeg. From this directory, install the recorded dependencies and download the pinned checkpoints. The main command generates all three scenes and outputs the panorama, depth, Gaussian world, MP4, browser viewer and SuperSplat PLY.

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
  --sdxl models/SDXL --depth models/DA2-small --output "$run"
```

Add `--scene ghibli-tea-valley`, `--scene meadow` or `--scene anime-indigo-lane` to generate one scene. To recreate the independent benchmark, run the same command with `--mode independent` and a fresh output directory. For the matched comparison, pass its `<scene>/final/world.npz` as `--baseline` to `synchronized_scene.py` with the corresponding `--scene`, `--input`, model paths and another fresh output directory. Use FFmpeg's `hstack=shortest=1` filter with the independent tour as the first input and the synchronized tour as the second. The provided `audit_join_metric.py` uses the Indigo Lane sample pairs and checks the recorded world hashes.

Open the generated `<scene>/viewer.html` with a WebGL 2 browser or import one of the candidate PLY files directly in SuperSplat. [SuperSplat editor](https://superspl.at/editor)

To render a forward tour from a bundled world on KCLOUD, run the following command after setting up the CUDA environment above. The route keyframes control the approach, both lateral turns and the final forward view.

```sh
scene=anime-indigo-lane
python render_candidate_tour.py --input inputs/candidate-tour.json --scene "$scene" \
  --world "candidates/$scene/world.npz" --output "$(mktemp -d)"
```

## Write-up

The draft uses the NeurIPS 2026 preprint template on A4. Put the official `neurips_2026.sty` next to the source and run `latexmk -pdf writeup-draft.tex`. Replace the team and student placeholders before saving the final file as `Team_{TEAM ID}_writeup.pdf`. [NeurIPS template](https://neurips.cc/Conferences/2026/CallForPapers) · [CreativeGen submission instructions](https://generative-models.kaist.ac.kr/creativegen/#what-to-submit)

[Earlier experiment records](EXPERIMENTS.md)
