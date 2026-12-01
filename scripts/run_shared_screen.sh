#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/human_shared336
python -u scripts/cohort_molecular.py \
  --manifest datasets/geo/development/raw/acquired.json \
  --candidates resources/shared336_candidates.json \
  --universe resources/shared336_universe.json \
  --out runs/human_shared336 2>&1 | tee runs/human_shared336/screen.log
