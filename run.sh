#!/usr/bin/env bash
# Brush Studio — start the local server (Linux / macOS / Apple Silicon)
#
# First run:
#   - creates a .venv
#   - installs PyTorch (MPS on Apple Silicon, CPU elsewhere)
#   - installs all other dependencies including SAM2
#   - downloads the LaMa and SAM2 checkpoints (~340 MB total, once only)
#
# Every subsequent run starts the server immediately.
#
# Usage:
#   ./run.sh              # starts on http://127.0.0.1:3000
#   PORT=8080 ./run.sh    # custom port
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-3000}"
HOST="${HOST:-127.0.0.1}"
PYTHON="${PYTHON:-python3}"

SAM2_CKPT="checkpoints/sam2.1_hiera_tiny.pt"
SAM2_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
LAMA_CKPT="$HOME/.cache/torch/hub/checkpoints/big-lama.pt"
LAMA_URL="https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"

# ── 1. Virtual environment ───────────────────────────────────────────────────
if [ ! -x ".venv/bin/python" ]; then
  echo "[studio] Creating .venv ..."
  "$PYTHON" -m venv .venv
fi
VPY=".venv/bin/python"
PIP="$VPY -m pip install --disable-pip-version-check -q"

# ── 2. Python packages ───────────────────────────────────────────────────────
if ! "$VPY" -c "import torch, cv2, numpy, filelock, imageio_ffmpeg, sam2" 2>/dev/null; then
  echo "[studio] Installing Python packages (first run, may take a few minutes) ..."

  # Detect Apple Silicon — use standard PyTorch wheel which includes MPS
  ARCH="$(uname -m)"
  if [ "$ARCH" = "arm64" ] && [ "$(uname)" = "Darwin" ]; then
    echo "[studio] Apple Silicon detected — installing PyTorch with MPS support ..."
    $PIP torch torchvision
  else
    echo "[studio] Installing CPU build of PyTorch ..."
    $PIP -r requirements-torch.txt
  fi

  # Install remaining deps (SAM2 builds without CUDA extension automatically)
  SAM2_BUILD_CUDA=0 $PIP -r requirements.txt
  echo "[studio] Packages installed."
fi

# ── 3. SAM2 checkpoint ───────────────────────────────────────────────────────
mkdir -p checkpoints
if [ ! -f "$SAM2_CKPT" ]; then
  echo "[studio] Downloading SAM2 checkpoint (~148 MB) ..."
  curl -L --progress-bar -o "$SAM2_CKPT" "$SAM2_URL"
  echo "[studio] SAM2 checkpoint saved."
fi

# ── 4. LaMa checkpoint ───────────────────────────────────────────────────────
mkdir -p "$(dirname "$LAMA_CKPT")"
if [ ! -f "$LAMA_CKPT" ]; then
  echo "[studio] Downloading LaMa checkpoint (~196 MB) ..."
  curl -L --progress-bar -o "$LAMA_CKPT" "$LAMA_URL"
  echo "[studio] LaMa checkpoint saved."
fi

# ── 5. Start ─────────────────────────────────────────────────────────────────
echo ""
echo "[studio] Starting Brush Studio on http://${HOST}:${PORT}"
echo "[studio] Open that URL in your browser. Press Ctrl+C to stop."
echo ""
exec "$VPY" server.py "$PORT" "$HOST"
