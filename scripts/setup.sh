#!/usr/bin/env bash
# Idempotent local setup. Creates .venv, installs PyTorch (CUDA if nvidia-smi is
# present, otherwise CPU), then installs SplatSqueeze in editable mode.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
cd "$ROOT"

if [ ! -x ".venv/bin/python" ]; then
  echo "[setup] creating virtual environment in .venv"
  "$PYTHON" -m venv .venv
else
  echo "[setup] reusing existing virtual environment in .venv"
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if ! python -c "import torch" >/dev/null 2>&1; then
  if [ "${SPLATSQUEEZE_TORCH_CPU:-0}" = "1" ] || ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[setup] installing CPU PyTorch (no NVIDIA GPU detected)"
    python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
  else
    echo "[setup] installing CUDA 12.8 PyTorch"
    python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.4"
  fi
else
  echo "[setup] PyTorch already installed"
fi

python -m pip install -e .
echo "[setup] done: $(python -m splatsqueeze --version)"
echo "[setup] try: .venv/bin/splatsqueeze compress samples/showroom.ply -o /tmp/showroom.compressed.ply"
