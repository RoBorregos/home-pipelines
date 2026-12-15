#!/usr/bin/env bash
# Runs the whole pipeline: setup, dataset, training, evaluation and copy to home2.
#
# Usage:
#   export UTENSIL_WEIGHTS_DIR=<home2>/docker/vision/trt_cache
#   ./vision/utensil_parts/run.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${UTENSIL_WEIGHTS_DIR:?set to <home2>/docker/vision/trt_cache}"

bash "$HERE/setup.sh"
# shellcheck disable=SC1091
source "$HERE/.venv/bin/activate"
python "$HERE/prepare_dataset.py"
python "$HERE/train.py"
python "$HERE/evaluate.py"
bash "$HERE/integrate.sh"
