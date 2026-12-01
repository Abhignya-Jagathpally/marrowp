#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=${MANIFEST:-datasets/human/manifest.json}
config=${CONFIG:-configs/human_nuclear.yaml}
registry=${REGISTRY:-resources/shared336_registry.json}
out=${OUT:-runs/human_nuclear336}
mkdir -p "$out"
# Avoid replacing earlier runs or mistakenly treating this as confirmation.
echo "[nuclear] exploratory development; manifest=$manifest registry=$registry config=$config out=$out"
bash scripts/run.sh "$config" --mode regional --manifest "$manifest" --registry "$registry" --out "$out" 2>&1 | tee "$out/train.log"
gzip -t "$out/oof_predictions.csv.gz"
sha256sum "$out/oof_predictions.csv.gz" > "$out/prediction.sha256"
echo "[nuclear] full gzip verified; upload intact, or split into chunks and retain hash"
