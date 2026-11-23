#!/usr/bin/env bash
# One-time world-generation environment ON THE KCLOUD VM.
#
# Disk on the shared VM is tight, so ~/worldgen-env does not reinstall torch: a .pth file
# exposes torch 2.6.0+cu124 (and its CUDA wheels) from ~/creativegen-env, and this venv
# installs only the packages whose versions the experiments pin.  Packages installed here
# take precedence over the base env; ~/creativegen-env itself is never modified.
#
# Weights: SDXL Base comes from the existing HF cache (allowed checkpoint
# stabilityai/stable-diffusion-xl-base-1.0).  DA3METRIC-LARGE is a non-generative depth model.
set -euo pipefail
BASE=${BASE_ENV:-$HOME/creativegen-env}
ENV=${WORLDGEN_ENV:-$HOME/worldgen-env}
MODELS=${WORLDGEN_MODELS:-$HOME/models}

[ -x "$ENV/bin/python" ] || python3 -m venv "$ENV"
site=$("$ENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')
"$BASE/bin/python" -c 'import site; print(site.getsitepackages()[0])' > "$site/_base_env.pth"

pip=("$ENV/bin/pip" install --no-cache-dir)
"${pip[@]}" "diffusers==0.35.2" "peft==0.17.1" "opencv-python-headless>=4.8,<5" "scipy>=1.11,<1.16" \
  "requests" "pytest"
# Depth Anything 3 (Apache-2.0 code; non-generative depth model). Install without pulling a
# second torch; add the runtime deps the API needs.
"${pip[@]}" --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3"
"${pip[@]}" einops omegaconf addict "huggingface_hub>=0.25" safetensors

mkdir -p "$MODELS"
"$ENV/bin/python" - "$MODELS" <<'EOF'
import sys
from huggingface_hub import snapshot_download

models = sys.argv[1]
sdxl = snapshot_download("stabilityai/stable-diffusion-xl-base-1.0", local_files_only=True)
da3 = snapshot_download("depth-anything/DA3METRIC-LARGE", local_dir=f"{models}/DA3METRIC-LARGE")
with open(f"{models}/paths.env", "w") as f:
    f.write(f"export SDXL_DIR={sdxl}\nexport DA3_DIR={da3}\n")
print(open(f"{models}/paths.env").read())
EOF
"$ENV/bin/python" -c "import torch, diffusers, peft, cv2; print(torch.__version__, torch.cuda.is_available(), diffusers.__version__, peft.__version__, cv2.__version__)"
