#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MANIFEST:?Set MANIFEST to paired molecular/image manifest}"
: "${SCREEN_AUDIT:?Set SCREEN_AUDIT to the restored screen audit.json}"
CONFIG=${CONFIG:-configs/multiscale_human.yaml}
DEVICE=${DEVICE:-cpu}
CACHE=${CACHE:-runs/human_multiscale_cache}
OUT=${OUT:-runs/human_multiscale_study}
flags=()
[[ ${PROVISIONAL:-0} == 1 ]] && flags+=(--allow-provisional)
[[ ${SUBSET:-0} == 1 ]] && flags+=(--allow-subset)
python -u main.py human-research cache --config "$CONFIG" --manifest "$MANIFEST" --screen-audit "$SCREEN_AUDIT" --device "$DEVICE" --out "$CACHE" "${flags[@]}"
python -u main.py human-research study --config "$CONFIG" --cache "$CACHE" --device "$DEVICE" --out "$OUT"
