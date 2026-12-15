#!/usr/bin/env bash
# Copies the trained weights to the folder home2's vision container loads them from.
# The previous weights are kept as utensil_parts.pt.bak.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:-$HERE/.data/runs/utensil_parts/weights/best.pt}"
WEIGHTS_DIR="${UTENSIL_WEIGHTS_DIR:?set to <home2>/docker/vision/trt_cache}"
DST="$WEIGHTS_DIR/utensil_parts.pt"

[[ -f "$SRC" ]] || { echo "ERROR: $SRC does not exist, run train.py first" >&2; exit 1; }
[[ -d "$WEIGHTS_DIR" ]] || { echo "ERROR: $WEIGHTS_DIR does not exist" >&2; exit 1; }

if [[ -f "$DST" ]]; then
  cp -f "$DST" "$DST.bak"
  echo "[integrate] backed up the previous weights to $DST.bak"
fi
cp -f "$SRC" "$DST"
# The TensorRT engine belongs to the old weights; vision builds a new one on its next start
rm -f "$WEIGHTS_DIR/utensil_parts.engine"
echo "[integrate] installed $DST"
