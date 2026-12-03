#!/usr/bin/env bash
set -euo pipefail

PY_BIN="${PYTHON_BIN:-}"
if [ -z "$PY_BIN" ]; then
  if [ -x ".venv/bin/python" ]; then
    PY_BIN=".venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="python3"
  else
    PY_BIN="python"
  fi
fi

echo "[DetectAnything] Using Python: $PY_BIN"
"$PY_BIN" -m pip install --upgrade pip
"$PY_BIN" -m pip install -r requirements-gpu.txt

echo "[DetectAnything] Checking CUDA / GPU visibility..."
"$PY_BIN" - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

echo "[DetectAnything] Setup complete. Start app with: npm run dev"
