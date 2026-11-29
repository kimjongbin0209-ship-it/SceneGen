# Extending a Pastoral Scene with Visibility-Checked Gaussian Fusion

The submission shows a static Alpine pasture with two grazing cows and a timber cabin. Its 12-second camera route starts behind the original view, passes the scene from both sides, and returns to its starting pose.

- [Walkthrough MP4](assets/meadow-tour.mp4)
- [Saved layered Gaussian world](assets/meadow-world.npz)
- [Report draft](writeup-draft.pdf)

## Open the scene

Open `replay/meadow/viewer.html` in a WebGL-capable browser when the local replay is available. Drag to look, use WASD to move, or play the recorded route. The reproduction script writes the same type of viewer under `expanded/explore/viewer.html`.

Import `replay/meadow/meadow.ply` into the [SuperSplat Editor](https://superspl.at/editor). Export it from the saved scene with NumPy and SciPy installed. The PLY contains the primary Gaussians. The browser viewer and MP4 show the render with the separate background layer included. [SuperSplat import guide](https://developer.playcanvas.com/user-manual/supersplat/editor/import-export/)

```sh
python export_splats.py assets/meadow-world.npz replay/meadow/meadow.ply
```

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

## Resources

- [SDXL Base 1.0 weights and license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [SDXL paper](https://arxiv.org/abs/2307.01952)
- [Depth Anything V2 Metric Outdoor Large checkpoint and license](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf) · [Depth Anything V2 paper](https://arxiv.org/abs/2406.09414)
- [3D Gaussian Splatting paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [gsplat 1.5.3](https://docs.gsplat.studio/versions/1.5.3/)
- [PyTorch](https://pytorch.org/) · [Diffusers 0.35.2](https://github.com/huggingface/diffusers/tree/v0.35.2) · [Transformers 4.55.4](https://github.com/huggingface/transformers/tree/v4.55.4) · [Accelerate](https://github.com/huggingface/accelerate) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [OpenCV](https://opencv.org/) · [Pillow](https://python-pillow.org/) · [FFmpeg](https://ffmpeg.org/)
