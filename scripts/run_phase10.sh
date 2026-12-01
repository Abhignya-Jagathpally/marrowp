#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u main.py verify-evidence
python -u main.py matched-reliability --config "${CONFIG:-configs/phase10.yaml}" --manifest "${MANIFEST:-datasets/human/manifest.json}" --out "${OUT:-runs/phase10_matched_reliability}"
