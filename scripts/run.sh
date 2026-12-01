#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config=${1:-configs/synthetic.yaml}
shift || true
python -u main.py --config "$config" "$@"
