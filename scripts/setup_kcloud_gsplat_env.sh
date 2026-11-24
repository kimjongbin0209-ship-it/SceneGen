#!/usr/bin/env bash
# World-level (3DGS) environment ON THE KCLOUD VM, matching the team's recorded runtime:
# Python 3.10.21, torch 2.6.0+cu124, gsplat 1.5.3 (CUDA extension built on first render with
# nvcc 12.0 from a user-space conda toolchain; no sudo, no driver changes).
#
#   bash scripts/setup_kcloud_gsplat_env.sh      # once
#   source ~/worldgen/runs/gsplat_activate.sh   # every session (written by this script)
#
# The first gsplat render compiles the extension (~5 min, MAX_JOBS=2).
set -euo pipefail
CONDA=${CONDA_ROOT:-$HOME/miniforge3}
if [ ! -x "$CONDA/bin/conda" ]; then
  curl -fsSL -o /tmp/miniforge.sh \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA"
fi
source "$CONDA/etc/profile.d/conda.sh"
conda create -y -n worldgen-gsplat --override-channels \
  -c nvidia/label/cuda-12.0.1 -c nvidia/label/cuda-12.0.0 -c conda-forge \
  python=3.10.21 pip cuda-toolkit=12.0.1 gcc_linux-64=11 gxx_linux-64=11
conda activate worldgen-gsplat

pip=(python -m pip install --no-cache-dir)
"${pip[@]}" torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"${pip[@]}" gsplat==1.5.3 ninja==1.13.2 numpy==2.2.6
"${pip[@]}" diffusers==0.35.2 peft==0.17.1 transformers==4.46.3 accelerate==1.1.1 \
  opencv-python-headless==4.12.0.88 scipy==1.15.3 omegaconf==2.3.0 addict==2.4.0 einops \
  "huggingface_hub>=0.25" safetensors requests pytest moviepy==1.0.3 imageio imageio-ffmpeg \
  plyfile trimesh==5.2.2 evo pycolmap
# DA3 at the commit recorded in docs/experiment-02/evidence/bedroom-kcloud-runtime.json.
"${pip[@]}" --no-deps \
  "git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"

mkdir -p "$HOME/worldgen/runs"
cat > "$HOME/worldgen/runs/gsplat_activate.sh" <<EOF
source "$CONDA/etc/profile.d/conda.sh"
conda activate worldgen-gsplat
export CUDA_HOME="\$CONDA_PREFIX" PATH="\$CONDA_PREFIX/bin:\$PATH" MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="\$HOME/.cache/worldgen-gsplat-ext"
export PYTHONPATH="\$HOME/worldgen:\${PYTHONPATH:-}"
EOF
nvcc --version | tail -2
python -c 'import torch, gsplat; print(torch.__version__, torch.version.cuda, gsplat.__version__, torch.cuda.get_device_name(0))'
