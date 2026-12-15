#!/usr/bin/env bash
# Creates .venv/, installs the dependencies and downloads the datasets into .data/.
# Safe to re-run: finished steps are skipped.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$HERE/.venv"

PYTHON_BIN=""
for candidate in python3.12 python3.11 python3.10; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$candidate"
    break
  fi
done
if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: need python3.10, python3.11 or python3.12 on PATH." >&2
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[setup] creating venv at $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[setup] NVIDIA GPU detected, installing CUDA torch wheels"
  pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
fi
pip install -r "$HERE/requirements.txt"

python "$HERE/download_data.py"

echo "[setup] done. Activate the venv with:  source $VENV_DIR/bin/activate"
