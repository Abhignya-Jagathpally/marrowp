#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/human_phase3
case "${1:-panel}" in
 panel)
   bash scripts/run.sh configs/human_development.yaml --mode catalog --accession GSE345302 --out datasets/geo/external 2>&1 | tee runs/human_phase3/external_catalog.log
   python -u scripts/human_phase3.py external --catalog datasets/geo/external/catalog.json --out datasets/geo/external/raw 2>&1 | tee runs/human_phase3/external_acquire.log
   python -u scripts/human_phase3.py panel --development datasets/geo/development/raw/acquired.json --external datasets/geo/external/raw/acquired.json --out runs/human_phase3/panel 2>&1 | tee runs/human_phase3/panel.log
   ;;
 pilot)
   shift
   bash scripts/run.sh configs/human_development.yaml --mode catalog --accession GSE299193 --out datasets/geo/development_full 2>&1 | tee runs/human_phase3/development_catalog.log
   python -u scripts/human_phase3.py pilot --catalog datasets/geo/development_full/catalog.json --acquired datasets/geo/development/raw/acquired.json --out datasets/geo/image_pilot "$@" 2>&1 | tee runs/human_phase3/pilot.log
   ;;
 *) echo 'Usage: bash scripts/run_phase3.sh panel | pilot [--level 1 --channel N --samples GSM...]' >&2; exit 2;;
esac
