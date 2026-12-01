#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
MANIFEST=${MANIFEST:-datasets/human/manifest.json}
WEIGHTS=${WEIGHTS:-resources/resnet18-f37072fd.pth}
CACHE=${CACHE:-runs/phase9c_image_features}
OUT=${OUT:-runs/phase9c_development}
if [[ ! -f "$WEIGHTS" ]]; then python -u phase9_tiles/main.py weights --out "$WEIGHTS"; fi
python -u phase9_tiles/main.py extract --manifest "$MANIFEST" --weights "$WEIGHTS" --out "$CACHE"
python -u phase9_tiles/main.py evaluate --manifest "$MANIFEST" --cache "$CACHE" --out "$OUT"
gzip -t "$OUT/oof_predictions.csv.gz"
