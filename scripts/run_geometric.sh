#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CACHE:?Set CACHE to intact human feature cache}"
: "${PRIOR_AUDIT:?Set PRIOR_AUDIT to previous human study audit.json}"
: "${OUT:?Choose a fresh output directory}"
python -u main.py geometric study --cache "$CACHE" --prior-audit "$PRIOR_AUDIT" --config "${CONFIG:-configs/geometric.yaml}" --device "${DEVICE:-cpu}" --out "$OUT"
python -u main.py geometric verify --run "$OUT" --out "${OUT}_verified"
