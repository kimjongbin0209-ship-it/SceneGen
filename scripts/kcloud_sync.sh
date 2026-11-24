#!/usr/bin/env bash
# Laptop <-> KCLOUD VM sync for the world-generation repo (pattern from AIC313-Project-CreativeGen).
# Uses its own remote dir (~/worldgen); ~/CreativeGen and ~/FastGen are never touched.
#   scripts/kcloud_sync.sh push            # code + docs + tests -> VM (writes CODE_VERSION)
#   scripts/kcloud_sync.sh pull [RUN]      # VM runs/RUN (or all runs, no *.npz/*.pt/*.safetensors) -> local runs/
#   scripts/kcloud_sync.sh pull-full RUN   # VM runs/RUN including arrays and adapters
set -euo pipefail
HOST=${KCLOUD_HOST:-kcloud}
REMOTE=${KCLOUD_DIR:-worldgen}   # relative to the remote home
cd "$(dirname "$0")/.."
case "${1:-push}" in
  push)
    ver="$(git rev-parse --short HEAD 2>/dev/null || echo nogit)"
    git diff --quiet 2>/dev/null || ver="${ver}-dirty"
    echo "$ver" > CODE_VERSION
    rsync -az --stats --exclude '.git/' --exclude '__pycache__/' --exclude '.DS_Store' --exclude '.venv/' \
      --exclude 'runs/' --exclude 'data/' --exclude 'build/' --exclude '.pytest_cache/' \
      --exclude '*.pdf' --exclude '*.mp4' \
      ./ "$HOST:$REMOTE/" | tail -2 ;;
  pull)
    mkdir -p runs
    rsync -az --stats --exclude '*.npz' --exclude '*.pt' --exclude '*.safetensors' \
      "$HOST:$REMOTE/runs/${2:-}" "runs/$(dirname "${2:-.}")/" | tail -2 ;;
  pull-full)
    [ -n "${2:-}" ] || { echo "usage: $0 pull-full RUN"; exit 1; }
    mkdir -p "runs/$(dirname "$2")"
    rsync -az --stats "$HOST:$REMOTE/runs/$2" "runs/$(dirname "$2")/" | tail -2 ;;
  *) echo "usage: $0 {push|pull [RUN]|pull-full RUN}"; exit 1 ;;
esac
