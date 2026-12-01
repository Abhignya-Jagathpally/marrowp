#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=${MANIFEST:-datasets/human/manifest.json}
config=${CONFIG:-configs/human_matched.yaml}
for track in 5001 336; do
    if [[ "$track" == 5001 ]]; then registry=resources/development5001_registry.json; else registry=resources/shared336_registry.json; fi
    out="runs/human_matched${track}"
    mkdir -p "$out"
    echo "[matched] track=$track manifest=$manifest registry=$registry out=$out"
    bash scripts/run.sh "$config" --mode regional --manifest "$manifest" --registry "$registry" --out "$out" 2>&1 | tee "$out/train.log"
    gzip -t "$out/oof_predictions.csv.gz"
    echo "[matched] verified gzip integrity for $out/oof_predictions.csv.gz"
done
