#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/human_cohort_feasibility
bash scripts/run.sh configs/study.yaml --mode acquire \
  --catalog resources/GSE299193_matrix_cells_catalog.json \
  --samples GSM9035029 GSM9035030 GSM9035031 GSM9035032 GSM9035033 GSM9035034 GSM9035035 GSM9035036 GSM9035037 GSM9035038 \
  --out datasets/geo/development/raw 2>&1 | tee runs/human_cohort_feasibility/acquire.log
python -u scripts/cohort_molecular.py --manifest datasets/geo/development/raw/acquired.json \
  --out runs/human_cohort_feasibility 2>&1 | tee runs/human_cohort_feasibility/screen.log
python scripts/human_power_plan.py --out runs/human_cohort_feasibility/power_plan.csv
