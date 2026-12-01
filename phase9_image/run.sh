#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u phase9_image/main.py pilot --config "${CONFIG:-phase9_image/configs/pilot.yaml}" --manifest "${MANIFEST:-datasets/human/manifest.json}" --backend "${BACKEND:-watershed}" --out "${OUT:-runs/phase9_image_pilot}"
