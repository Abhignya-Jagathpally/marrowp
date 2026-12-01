#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u main.py verify-evidence
python -m unittest discover -s tests -p 'test_multiscale_*.py' -v
python -u main.py research-smoke --config "${CONFIG:-configs/multiscale_smoke.yaml}" --out "${OUT:-runs/research_smoke}"
